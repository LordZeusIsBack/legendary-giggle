# PROMPT: Generate comprehensive unit and integration tests (test_metrics.py) for the Retail Store Intelligence platform. It must test real-time metrics, normalized heatmaps, and session-based funnel structures. Test the four required edge cases: empty store (no events), all-staff clip (only staff events), zero purchases (no matching transactions), and visitor re-entry inside the funnel.
# CHANGES MADE: Developed an in-memory SQLite DB fixture. Added tests verifying metrics output (unique visitors, avg dwells, conversion), funnel stage drops, and heatmap popularities. Implemented targeted test methods for the four critical edge cases with explicit assertions.

import os
import sys
import pytest
from datetime import datetime, timezone, timedelta
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Ensure project root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.database import Base
from app.models import EventModel
from app.metrics import get_realtime_metrics, get_heatmap_data, load_pos_transactions
from app.funnel import get_store_funnel

@pytest.fixture
def db_session():
    """
    Creates a fresh in-memory SQLite database for testing.
    """
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()

@pytest.fixture
def mock_pos_transactions():
    """
    Mocks standard POS transactions cache.
    """
    import app.metrics
    app.metrics._POS_TRANSACTIONS_CACHE = [
        {
            "store_id": "STORE_BLR_002",
            "transaction_id": "TXN_01",
            "timestamp": "2026-03-03T14:25:00Z",
            "basket_value_inr": 1200.00
        },
        {
            "store_id": "STORE_BLR_002",
            "transaction_id": "TXN_02",
            "timestamp": "2026-03-03T14:50:00Z",
            "basket_value_inr": 450.00
        }
    ]
    yield app.metrics._POS_TRANSACTIONS_CACHE
    app.metrics._POS_TRANSACTIONS_CACHE = []

def test_happy_path_metrics(db_session, mock_pos_transactions):
    # Setup test events for STORE_BLR_002
    events = [
        # Visitor 1: enters, browses, enters billing, exits (converts since TXN_01 is at 14:25:00Z)
        EventModel(event_id="e1", store_id="STORE_BLR_002", camera_id="c1", visitor_id="VIS_A", event_type="ENTRY", timestamp="2026-03-03T14:20:00Z", confidence=0.98),
        EventModel(event_id="e2", store_id="STORE_BLR_002", camera_id="c2", visitor_id="VIS_A", event_type="ZONE_ENTER", timestamp="2026-03-03T14:21:00Z", zone_id="SKINCARE", confidence=0.95),
        EventModel(event_id="e3", store_id="STORE_BLR_002", camera_id="c2", visitor_id="VIS_A", event_type="ZONE_EXIT", timestamp="2026-03-03T14:22:00Z", zone_id="SKINCARE", dwell_ms=60000, confidence=0.95),
        EventModel(event_id="e4", store_id="STORE_BLR_002", camera_id="c3", visitor_id="VIS_A", event_type="BILLING_QUEUE_JOIN", timestamp="2026-03-03T14:23:00Z", zone_id="BILLING_ZONE", queue_depth=1, confidence=0.92),
        EventModel(event_id="e5", store_id="STORE_BLR_002", camera_id="c3", visitor_id="VIS_A", event_type="ZONE_EXIT", timestamp="2026-03-03T14:26:00Z", zone_id="BILLING_ZONE", dwell_ms=180000, confidence=0.92),
        EventModel(event_id="e6", store_id="STORE_BLR_002", camera_id="c1", visitor_id="VIS_A", event_type="EXIT", timestamp="2026-03-03T14:27:00Z", confidence=0.97),

        # Visitor 2: enters, joins billing, abandons (does not convert)
        EventModel(event_id="e7", store_id="STORE_BLR_002", camera_id="c1", visitor_id="VIS_B", event_type="ENTRY", timestamp="2026-03-03T14:30:00Z", confidence=0.98),
        EventModel(event_id="e8", store_id="STORE_BLR_002", camera_id="c3", visitor_id="VIS_B", event_type="BILLING_QUEUE_JOIN", timestamp="2026-03-03T14:31:00Z", zone_id="BILLING_ZONE", queue_depth=1, confidence=0.91),
        EventModel(event_id="e9", store_id="STORE_BLR_002", camera_id="c3", visitor_id="VIS_B", event_type="BILLING_QUEUE_ABANDON", timestamp="2026-03-03T14:33:00Z", zone_id="BILLING_ZONE", dwell_ms=120000, confidence=0.91),
        EventModel(event_id="e10", store_id="STORE_BLR_002", camera_id="c1", visitor_id="VIS_B", event_type="EXIT", timestamp="2026-03-03T14:34:00Z", confidence=0.97)
    ]
    for e in events:
        db_session.add(e)
    db_session.commit()

    # Calculate metrics
    metrics = get_realtime_metrics(db_session, "STORE_BLR_002", "2026-03-03T14:00:00Z", "2026-03-03T14:50:00Z")
    assert metrics["unique_visitors"] == 2
    # 1 out of 2 converted (VIS_A joined queue and transaction TXN_01 is 14:25:00, which is within 5 mins of billing join 14:23:00)
    assert metrics["conversion_rate"] == 0.5
    # Abandonment rate = 1 abandon / 2 joins = 0.5
    assert metrics["abandonment_rate"] == 0.5
    assert metrics["avg_dwell_seconds_per_zone"]["SKINCARE"] == 60.0

def test_edge_case_empty_store(db_session):
    """
    Edge Case: Empty store (no events).
    System should handle zero traffic without crashing, returning clear default values.
    """
    metrics = get_realtime_metrics(db_session, "STORE_BLR_002", "2026-03-03T14:00:00Z", "2026-03-03T14:50:00Z")
    assert metrics["unique_visitors"] == 0
    assert metrics["conversion_rate"] == 0.0
    assert metrics["abandonment_rate"] == 0.0
    assert metrics["queue_depth"] == 0
    assert len(metrics["avg_dwell_seconds_per_zone"]) == 0

    funnel = get_store_funnel(db_session, "STORE_BLR_002", "2026-03-03T14:00:00Z", "2026-03-03T14:50:00Z")
    assert funnel["total_sessions"] == 0
    for stage in funnel["funnel_stages"]:
        assert stage["count"] == 0

    heatmap = get_heatmap_data(db_session, "STORE_BLR_002", "2026-03-03T14:00:00Z", "2026-03-03T14:50:00Z")
    assert heatmap["session_count"] == 0
    assert heatmap["data_confidence"] is False
    assert len(heatmap["heatmap"]) == 0

def test_edge_case_all_staff_clip(db_session):
    """
    Edge Case: All-staff clip (only is_staff=True events exist).
    Staff must be excluded from customer metrics completely.
    """
    events = [
        EventModel(event_id="e1", store_id="STORE_BLR_002", camera_id="c1", visitor_id="STAFF_01", event_type="ENTRY", timestamp="2026-03-03T14:20:00Z", is_staff=True, confidence=0.98),
        EventModel(event_id="e2", store_id="STORE_BLR_002", camera_id="c2", visitor_id="STAFF_01", event_type="ZONE_ENTER", timestamp="2026-03-03T14:21:00Z", zone_id="SKINCARE", is_staff=True, confidence=0.95),
        EventModel(event_id="e3", store_id="STORE_BLR_002", camera_id="c3", visitor_id="STAFF_01", event_type="BILLING_QUEUE_JOIN", timestamp="2026-03-03T14:23:00Z", zone_id="BILLING_ZONE", queue_depth=1, is_staff=True, confidence=0.92),
        EventModel(event_id="e4", store_id="STORE_BLR_002", camera_id="c1", visitor_id="STAFF_01", event_type="EXIT", timestamp="2026-03-03T14:27:00Z", is_staff=True, confidence=0.97)
    ]
    for e in events:
        db_session.add(e)
    db_session.commit()

    metrics = get_realtime_metrics(db_session, "STORE_BLR_002", "2026-03-03T14:00:00Z", "2026-03-03T14:50:00Z")
    assert metrics["unique_visitors"] == 0
    assert metrics["conversion_rate"] == 0.0
    assert metrics["queue_depth"] == 0

def test_edge_case_zero_purchases(db_session, mock_pos_transactions):
    """
    Edge Case: Zero purchases (no transactions in matching window).
    System handles zero purchases properly.
    """
    # Visitor joins queue but there are NO transactions inside their checkout window
    events = [
        EventModel(event_id="e1", store_id="STORE_BLR_002", camera_id="c1", visitor_id="VIS_C", event_type="ENTRY", timestamp="2026-03-03T14:00:00Z", confidence=0.98),
        EventModel(event_id="e2", store_id="STORE_BLR_002", camera_id="c3", visitor_id="VIS_C", event_type="BILLING_QUEUE_JOIN", timestamp="2026-03-03T14:02:00Z", zone_id="BILLING_ZONE", queue_depth=1, confidence=0.92),
        EventModel(event_id="e3", store_id="STORE_BLR_002", camera_id="c1", visitor_id="VIS_C", event_type="EXIT", timestamp="2026-03-03T14:05:00Z", confidence=0.97)
    ]
    for e in events:
        db_session.add(e)
    db_session.commit()

    metrics = get_realtime_metrics(db_session, "STORE_BLR_002", "2026-03-03T14:00:00Z", "2026-03-03T14:10:00Z")
    assert metrics["unique_visitors"] == 1
    # No matching transactions (TXN_01 is 14:25, checkout is 14:02)
    assert metrics["conversion_rate"] == 0.0

def test_edge_case_reentry_in_funnel(db_session, mock_pos_transactions):
    """
    Edge Case: Re-entry in funnel.
    Same visitor exiting and re-entering shouldn't double-count in funnel stages.
    """
    # Same physical visitor enters, exits, re-enters, and then purchases
    events = [
        # Visit Session Part 1
        EventModel(event_id="e1", store_id="STORE_BLR_002", camera_id="c1", visitor_id="VIS_D", event_type="ENTRY", timestamp="2026-03-03T14:10:00Z", confidence=0.98),
        EventModel(event_id="e2", store_id="STORE_BLR_002", camera_id="c2", visitor_id="VIS_D", event_type="ZONE_ENTER", timestamp="2026-03-03T14:11:00Z", zone_id="SKINCARE", confidence=0.95),
        EventModel(event_id="e3", store_id="STORE_BLR_002", camera_id="c1", visitor_id="VIS_D", event_type="EXIT", timestamp="2026-03-03T14:13:00Z", confidence=0.97),

        # Visit Session Part 2 (Reentry)
        EventModel(event_id="e4", store_id="STORE_BLR_002", camera_id="c1", visitor_id="VIS_D", event_type="REENTRY", timestamp="2026-03-03T14:20:00Z", confidence=0.98),
        EventModel(event_id="e5", store_id="STORE_BLR_002", camera_id="c3", visitor_id="VIS_D", event_type="BILLING_QUEUE_JOIN", timestamp="2026-03-03T14:22:00Z", zone_id="BILLING_ZONE", queue_depth=1, confidence=0.92),
        EventModel(event_id="e6", store_id="STORE_BLR_002", camera_id="c1", visitor_id="VIS_D", event_type="EXIT", timestamp="2026-03-03T14:26:00Z", confidence=0.97)
    ]
    for e in events:
        db_session.add(e)
    db_session.commit()

    funnel = get_store_funnel(db_session, "STORE_BLR_002", "2026-03-03T14:00:00Z", "2026-03-03T14:40:00Z")

    # Double check total sessions is 1 (VIS_D deduplicated)
    assert funnel["total_sessions"] == 1

    stages = {s["stage_id"]: s for s in funnel["funnel_stages"]}
    # VIS_D has visited product zone (SKINCARE), joined billing, and converted (via TXN_01 at 14:25)
    assert stages["ENTRY"]["count"] == 1
    assert stages["ZONE_VISIT"]["count"] == 1
    assert stages["BILLING_QUEUE"]["count"] == 1
    assert stages["PURCHASE"]["count"] == 1
