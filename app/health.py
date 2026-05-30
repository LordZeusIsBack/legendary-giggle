# PROMPT: Create the service health monitor (health.py) for the Retail Store Intelligence platform. It must check database connectivity, determine the last event timestamp for each active store, and trigger a STALE_FEED warning if feed lag exceeds 10 minutes.
# CHANGES MADE: Implemented get_system_health method that verifies SQL connections, fetches last event dates per store, compares them with UTC now, and populates lag times and STALE_FEED warnings.

import logging
from datetime import datetime, timezone
from typing import Dict, Any
from sqlalchemy.orm import Session
from sqlalchemy import func
from app.models import EventModel

logger = logging.getLogger("StoreHealth")

def get_system_health(db: Session) -> Dict[str, Any]:
    """
    Computes system health status.
    Verifies DB connectivity, gets last event timestamp per store,
    and returns a STALE_FEED warning if any store feed is lagged by >10 minutes.
    """
    # 1. Verify database connection
    try:
        # A simple query to verify SQLite connection
        from sqlalchemy import text
        db.execute(text("SELECT 1")).scalar()
        db_status = "UP"
    except Exception as e:
        logger.error(f"Database health check failed: {e}")
        db_status = "DOWN"
        return {
            "status": "DOWN",
            "database": "UNAVAILABLE",
            "error": str(e)
        }

    # 2. Get last event timestamp per store
    store_feeds = {}
    stale_warning_triggered = False

    try:
        last_events = db.query(
            EventModel.store_id,
            func.max(EventModel.timestamp)
        ).group_by(EventModel.store_id).all()

        now = datetime.now(timezone.utc)

        for store_id, last_time_str in last_events:
            if not last_time_str:
                continue

            try:
                last_dt = datetime.fromisoformat(last_time_str.replace("Z", "+00:00"))
                lag_seconds = (now - last_dt).total_seconds()
            except Exception:
                lag_seconds = None

            is_stale = lag_seconds is not None and lag_seconds > 600  # 10 minutes = 600s
            status = "STALE_FEED" if is_stale else "OK"
            if is_stale:
                stale_warning_triggered = True

            store_feeds[store_id] = {
                "last_event_timestamp": last_time_str,
                "lag_seconds": round(lag_seconds) if lag_seconds is not None else None,
                "status": status
            }
    except Exception as e:
        logger.error(f"Error querying last events: {e}")
        return {
            "status": "DEGRADED",
            "database": "UP",
            "error": f"Failed to retrieve store feed statuses: {str(e)}"
        }

    overall_status = "WARN" if stale_warning_triggered else "OK"

    return {
        "status": overall_status,
        "database": db_status,
        "timestamp": now.isoformat(),
        "store_feeds": store_feeds
    }
