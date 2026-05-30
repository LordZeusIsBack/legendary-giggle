# PROMPT: Generate integration tests (test_api.py) for the Retail Store Intelligence platform's FastAPI layer using TestClient. Test all REST endpoints: POST /events/ingest (happy path, batch, partial success, duplicate handling), GET /stores/{id}/metrics, GET /stores/{id}/funnel, GET /stores/{id}/heatmap, GET /stores/{id}/anomalies, and GET /health (including STALE_FEED alerts). Include structured prompt headers.
# CHANGES MADE: Developed clean client integration tests. Mocked POS files and structured test payloads. Added testing for duplicate rejection headers, empty query fallbacks, global 503 database operational errors, and feed latency stale warnings.

import os
import sys
import pytest
from datetime import datetime, timezone, timedelta
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import OperationalError

# Ensure project root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.database import Base, get_db
from app.models import EventModel
from app.main import app

# Create persistent DB engine specifically for API integration tests
DB_FILE = "test_integration.db"
engine = create_engine(f"sqlite:///./{DB_FILE}", connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Dependency override
def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()

app.dependency_overrides[get_db] = override_get_db

@pytest.fixture(autouse=True)
def run_around_tests():
    # Setup: Create tables
    Base.metadata.create_all(bind=engine)
    # Mock transactions
    import app.metrics
    app.metrics._POS_TRANSACTIONS_CACHE = [
        {"store_id": "STORE_BLR_002", "transaction_id": "TXN_T1", "timestamp": "2026-03-03T14:25:00Z", "basket_value_inr": 1200.0}
    ]
    yield
    # Teardown: Drop tables and clean up DB file
    Base.metadata.drop_all(bind=engine)
    app.metrics._POS_TRANSACTIONS_CACHE = []
    # Dispose engine to close active connection pools
    engine.dispose()
    if os.path.exists(DB_FILE):
        try:
            os.remove(DB_FILE)
        except Exception:
            pass

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "OK"
    assert data["database"] == "UP"

def test_events_ingest_happy_path():
    event_payload = [
        {
            "event_id": "e_ing_1",
            "store_id": "STORE_BLR_002",
            "camera_id": "CAM_ENTRY_01",
            "visitor_id": "VIS_ING_A",
            "event_type": "ENTRY",
            "timestamp": "2026-03-03T14:20:00Z",
            "zone_id": None,
            "dwell_ms": 0,
            "is_staff": False,
            "confidence": 0.96,
            "metadata": {
                "queue_depth": None,
                "sku_zone": None,
                "session_seq": 1
            }
        }
    ]
    response = client.post("/events/ingest", json=event_payload)
    assert response.status_code == 201
    data = response.json()
    assert data["status"] == "success"
    assert data["ingested_count"] == 1
    assert data["duplicate_count"] == 0
    assert data["failed_count"] == 0

def test_events_ingest_duplicates_and_validation_errors():
    event_payload = [
        # 1. Valid event
        {
            "event_id": "e_ing_2",
            "store_id": "STORE_BLR_002",
            "camera_id": "CAM_ENTRY_01",
            "visitor_id": "VIS_ING_B",
            "event_type": "ENTRY",
            "timestamp": "2026-03-03T14:20:00Z",
            "confidence": 0.95,
            "metadata": {"session_seq": 1}
        },
        # 2. Duplicate of the same valid event in same batch
        {
            "event_id": "e_ing_2",
            "store_id": "STORE_BLR_002",
            "camera_id": "CAM_ENTRY_01",
            "visitor_id": "VIS_ING_B",
            "event_type": "ENTRY",
            "timestamp": "2026-03-03T14:20:00Z",
            "confidence": 0.95,
            "metadata": {"session_seq": 1}
        },
        # 3. Invalid Event Type validation error
        {
            "event_id": "e_ing_3",
            "store_id": "STORE_BLR_002",
            "camera_id": "CAM_ENTRY_01",
            "visitor_id": "VIS_ING_B",
            "event_type": "INVALID_TYPE",
            "timestamp": "2026-03-03T14:20:00Z",
            "confidence": 0.95,
            "metadata": {"session_seq": 1}
        }
    ]
    response = client.post("/events/ingest", json=event_payload)
    assert response.status_code == 201
    data = response.json()
    assert data["status"] == "partial_success"
    assert data["ingested_count"] == 1
    assert data["duplicate_count"] == 1
    assert data["failed_count"] == 1
    assert len(data["errors"]) == 1
    assert "Invalid event_type" in data["errors"][0]["error"]

def test_events_ingest_too_large():
    # Payload over 500 events
    large_payload = [{"event_id": f"e_{i}"} for i in range(505)]
    response = client.post("/events/ingest", json=large_payload)
    assert response.status_code == 400
    assert "Batch size exceeds" in response.json()["detail"]

def test_get_store_metrics_and_analytics():
    # Ingest baseline events first
    events = [
        {
            "event_id": "ev_1", "store_id": "STORE_BLR_002", "camera_id": "c1",
            "visitor_id": "VIS_M", "event_type": "ENTRY", "timestamp": "2026-03-03T14:20:00Z",
            "confidence": 0.98, "metadata": {"session_seq": 1}
        },
        {
            "event_id": "ev_2", "store_id": "STORE_BLR_002", "camera_id": "c3",
            "visitor_id": "VIS_M", "event_type": "BILLING_QUEUE_JOIN", "timestamp": "2026-03-03T14:23:00Z",
            "zone_id": "BILLING_ZONE", "confidence": 0.95, "metadata": {"session_seq": 2, "queue_depth": 1}
        }
    ]
    client.post("/events/ingest", json=events)

    # 1. Test /metrics
    resp_metrics = client.get("/stores/STORE_BLR_002/metrics?start_time=2026-03-03T14:00:00Z&end_time=2026-03-03T14:40:00Z")
    assert resp_metrics.status_code == 200
    m_data = resp_metrics.json()
    assert m_data["unique_visitors"] == 1
    # Converted via TXN_T1 at 14:25:00
    assert m_data["conversion_rate"] == 1.0

    # 2. Test /funnel
    resp_funnel = client.get("/stores/STORE_BLR_002/funnel?start_time=2026-03-03T14:00:00Z&end_time=2026-03-03T14:40:00Z")
    assert resp_funnel.status_code == 200
    f_data = resp_funnel.json()
    assert f_data["total_sessions"] == 1
    assert f_data["funnel_stages"][0]["count"] == 1  # Entry

    # 3. Test /heatmap
    resp_heatmap = client.get("/stores/STORE_BLR_002/heatmap?start_time=2026-03-03T14:00:00Z&end_time=2026-03-03T14:40:00Z")
    assert resp_heatmap.status_code == 200
    h_data = resp_heatmap.json()
    assert h_data["session_count"] == 1
    assert h_data["data_confidence"] is False  # < 20 sessions

    # 4. Test /anomalies
    resp_anomalies = client.get("/stores/STORE_BLR_002/anomalies")
    assert resp_anomalies.status_code == 200

def test_stale_feed_lag_health():
    # Insert an old event (lag > 10 mins)
    stale_time = (datetime.now(timezone.utc) - timedelta(minutes=15)).isoformat()
    events = [
        {
            "event_id": "ev_stale", "store_id": "STORE_BLR_002", "camera_id": "c1",
            "visitor_id": "VIS_STALE", "event_type": "ENTRY", "timestamp": stale_time,
            "confidence": 0.98, "metadata": {"session_seq": 1}
        }
    ]
    client.post("/events/ingest", json=events)

    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    # status should be WARN because of STALE_FEED
    assert data["status"] == "WARN"
    assert data["store_feeds"]["STORE_BLR_002"]["status"] == "STALE_FEED"
    assert data["store_feeds"]["STORE_BLR_002"]["lag_seconds"] > 600

def test_database_unavailable_503():
    # Force a database exception by overriding get_db dependency to raise an OperationalError
    def mock_db_down():
        raise OperationalError("SELECT 1", {}, Exception("Database connection timed out"))

    app.dependency_overrides[get_db] = mock_db_down
    try:
        response = client.get("/health")
        assert response.status_code == 503
        data = response.json()
        assert data["error"] == "Service Unavailable"
        assert "Database is temporarily unavailable" in data["message"]
    finally:
        # Reset override
        app.dependency_overrides[get_db] = override_get_db
