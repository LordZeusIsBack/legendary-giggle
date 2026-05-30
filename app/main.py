# PROMPT: Create the main FastAPI entrypoint (main.py) for the Retail Store Intelligence platform. It must expose endpoints for ingestion, store metrics, funnel, heatmaps, anomalies, and health. It must include custom logging middleware that outputs a JSON-structured trace including trace_id, store_id, endpoint, latency, and status. It must gracefully handle database exceptions as HTTP 503.
# CHANGES MADE: Developed full FastAPI routes mapped to core modules. Created SQLite DB schema initialization on startup. Implemented custom traceback logging middleware, UUID trace_id generation, and a global SQLAlchemy DatabaseError handler to return JSON structured 503 responses.

import time
import uuid
import logging
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy.exc import DBAPIError, OperationalError

from app.database import engine, Base, get_db
from app.models import RetailEvent
from app.ingestion import ingest_events_batch
from app.metrics import get_realtime_metrics, get_heatmap_data
from app.funnel import get_store_funnel
from app.anomalies import get_store_anomalies
from app.health import get_system_health

# Initialize Logger
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("APIGateway")

app = FastAPI(
    title="Apex Retail Store Intelligence API",
    description="Real-time physical store analytics platform",
    version="1.0.0"
)

# Initialize database tables on startup
@app.on_event("startup")
def startup_event():
    logger.info("Initializing SQLite database tables...")
    Base.metadata.create_all(bind=engine)
    logger.info("Database initialized successfully.")

# Global Exception Handler for Database Down -> HTTP 503
@app.exception_handler(DBAPIError)
async def db_exception_handler(request: Request, exc: DBAPIError):
    logger.critical(f"Database connection error: {exc}")
    return JSONResponse(
        status_code=503,
        content={
            "error": "Service Unavailable",
            "message": "Database is temporarily unavailable. Please try again later.",
            "detail": str(exc.__dict__.get("orig", exc))
        }
    )

@app.exception_handler(OperationalError)
async def db_operational_exception_handler(request: Request, exc: OperationalError):
    logger.critical(f"Database operational error: {exc}")
    return JSONResponse(
        status_code=503,
        content={
            "error": "Service Unavailable",
            "message": "Database is temporarily unavailable. Please try again later.",
            "detail": str(exc.orig) if exc.orig else str(exc)
        }
    )

# Structured Logging Middleware
@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    trace_id = request.headers.get("X-Trace-ID", str(uuid.uuid4()))
    start_time = time.perf_counter()

    # Extract store_id from path if available
    path_parts = request.url.path.strip("/").split("/")
    store_id = None
    if len(path_parts) >= 2 and path_parts[0] == "stores":
        store_id = path_parts[1]

    response = None
    try:
        response = await call_next(request)
    except Exception as e:
        # Fallback logging for unhandled route exceptions
        latency = (time.perf_counter() - start_time) * 1000
        log_data = {
            "trace_id": trace_id,
            "store_id": store_id,
            "endpoint": request.url.path,
            "method": request.method,
            "latency_ms": round(latency, 2),
            "status_code": 500,
            "error": str(e)
        }
        logger.error(f"REQUEST_LOG: {log_data}")
        raise e

    latency = (time.perf_counter() - start_time) * 1000

    # Capture event count for ingest endpoint if possible
    event_count = None
    if request.url.path == "/events/ingest" and request.method == "POST":
        # Note: We avoid reading the raw request body here as it drains the stream,
        # but in custom middleware we can track it or leave it in route handler.
        # We'll pass it back from headers or log it in route handler directly.
        event_count = response.headers.get("X-Ingested-Count")

    log_data = {
        "trace_id": trace_id,
        "store_id": store_id,
        "endpoint": request.url.path,
        "method": request.method,
        "latency_ms": round(latency, 2),
        "status_code": response.status_code
    }
    if event_count:
        log_data["event_count"] = int(event_count)

    logger.info(f"REQUEST_LOG: {log_data}")
    response.headers["X-Trace-ID"] = trace_id
    return response

# Routes

@app.post("/events/ingest", status_code=201)
def ingest_events(events: List[Dict[str, Any]], response: Response, db: Session = Depends(get_db)):
    """
    Ingests a batch of up to 500 store events.
    Returns counts of succeeded/failed events and detailed error parsing.
    """
    try:
        success_count, errors, duplicate_count = ingest_events_batch(db, events)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    response.headers["X-Ingested-Count"] = str(success_count)

    status = "success"
    if errors and success_count > 0:
        status = "partial_success"
    elif errors and success_count == 0:
        status = "failed"

    return {
        "status": status,
        "ingested_count": success_count,
        "duplicate_count": duplicate_count,
        "failed_count": len(errors),
        "errors": errors
    }

@app.get("/stores/{store_id}/metrics")
def get_metrics(store_id: str, start_time: Optional[str] = None, end_time: Optional[str] = None, db: Session = Depends(get_db)):
    """
    Returns unique visitors, conversion rate, average zone dwells, queue depth, and abandonment rate.
    """
    metrics = get_realtime_metrics(db, store_id, start_time, end_time)
    return metrics

@app.get("/stores/{store_id}/funnel")
def get_funnel(store_id: str, start_time: Optional[str] = None, end_time: Optional[str] = None, db: Session = Depends(get_db)):
    """
    Returns the session-based sequential funnel stage conversion & drop-offs.
    """
    funnel = get_store_funnel(db, store_id, start_time, end_time)
    return funnel

@app.get("/stores/{store_id}/heatmap")
def get_heatmap(store_id: str, start_time: Optional[str] = None, end_time: Optional[str] = None, db: Session = Depends(get_db)):
    """
    Returns normalized frequency and dwell grids per zone for heatmap rendering.
    """
    heatmap = get_heatmap_data(db, store_id, start_time, end_time)
    return heatmap

@app.get("/stores/{store_id}/anomalies")
def get_anomalies(store_id: str, db: Session = Depends(get_db)):
    """
    Returns active operational anomalies with severity and suggested actions.
    """
    anomalies = get_store_anomalies(db, store_id)
    return anomalies

@app.get("/health")
def get_health(db: Session = Depends(get_db)):
    """
    Performs database and feed lag health diagnostics.
    """
    health = get_system_health(db)
    if health["status"] == "DOWN":
        return JSONResponse(status_code=503, content=health)
    return health
