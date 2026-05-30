# PROMPT: Generate comprehensive unit tests (test_anomalies.py) for the Retail Store Intelligence platform's anomaly detection engine. Test active anomaly triggers for Queue Spike, Conversion Drop (comparing live 2-hour rates against 7-day baselines), and Dead Zone (lack of shopping zone visits in 30 minutes). Include severity levels (INFO/WARN/CRITICAL) and suggested actions.
# CHANGES MADE: Developed clean unit tests using an in-memory database. Added mock events to manually trigger each anomaly type, and validated both severity labels and expected suggested action strings.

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
from app.anomalies import get_store_anomalies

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

def test_queue_spike_anomaly(db_session):
    # Trigger CRITICAL queue spike (queue depth >= 8) by adding 9 active visitors in queue
    for i in range(9):
        db_session.add(EventModel(
            event_id=f"e_spike_{i}", store_id="STORE_BLR_002", camera_id="c3",
            visitor_id=f"VIS_SPIKE_{i}", event_type="BILLING_QUEUE_JOIN",
            timestamp=datetime.now(timezone.utc).isoformat(),
            zone_id="BILLING_ZONE", queue_depth=9, confidence=0.95,
            is_staff=False
        ))
    db_session.commit()

    anomalies = get_store_anomalies(db_session, "STORE_BLR_002")
    queue_anom = [a for a in anomalies if a["anomaly_type"] == "BILLING_QUEUE_SPIKE"]

    assert len(queue_anom) == 1
    assert queue_anom[0]["severity"] == "CRITICAL"
    assert "backup cashier" in queue_anom[0]["suggested_action"].lower()

def test_dead_zone_anomaly(db_session):
    # When no events are present, all zones are flagged as dead zones (except BILLING_ZONE)
    anomalies = get_store_anomalies(db_session, "STORE_BLR_002")
    dead_zones = [a for a in anomalies if a["anomaly_type"] == "DEAD_ZONE"]

    # All three zones (SKINCARE, COSMETICS, FRAGRANCE) should be dead
    assert len(dead_zones) == 3
    assert all(dz["severity"] == "WARN" for dz in dead_zones)

    # Let's add a recent visit to SKINCARE to clear it from dead zones
    recent_event = EventModel(
        event_id="e2", store_id="STORE_BLR_002", camera_id="c2",
        visitor_id="VIS_B", event_type="ZONE_ENTER",
        timestamp=datetime.now(timezone.utc).isoformat(),
        zone_id="SKINCARE", confidence=0.98, is_staff=False
    )
    db_session.add(recent_event)
    db_session.commit()

    anomalies2 = get_store_anomalies(db_session, "STORE_BLR_002")
    dead_zones2 = [a for a in anomalies2 if a["anomaly_type"] == "DEAD_ZONE"]

    # Now only COSMETICS and FRAGRANCE should be dead
    assert len(dead_zones2) == 2
    assert not any(dz["message"].find("SKINCARE") != -1 for dz in dead_zones2)

def test_conversion_drop_anomaly(db_session):
    # We need to simulate a drop in conversion:
    # 7-day conversion baseline should be high.
    # 2-hour conversion should be low.
    import app.metrics
    # Mock transactions
    app.metrics._POS_TRANSACTIONS_CACHE = [
        # Match baseline conversions (7 days ago)
        {"store_id": "STORE_BLR_002", "transaction_id": "TXN_BASE_1", "timestamp": (datetime.now(timezone.utc) - timedelta(days=2)).isoformat(), "basket_value_inr": 1000.0},
        # No transactions in last 2 hours
    ]

    # Baseline visitors (converts)
    base_time = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    db_session.add(EventModel(event_id="eb1", store_id="STORE_BLR_002", camera_id="c1", visitor_id="V_B1", event_type="ENTRY", timestamp=base_time, confidence=0.95, is_staff=False))
    db_session.add(EventModel(event_id="eb2", store_id="STORE_BLR_002", camera_id="c3", visitor_id="V_B1", event_type="BILLING_QUEUE_JOIN", timestamp=base_time, zone_id="BILLING_ZONE", confidence=0.95, is_staff=False))
    db_session.add(EventModel(event_id="eb3", store_id="STORE_BLR_002", camera_id="c1", visitor_id="V_B1", event_type="EXIT", timestamp=base_time, confidence=0.95, is_staff=False))

    # Live 2-hour visitors (joins billing but fails to convert because no recent POS transactions)
    live_time = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
    # Need at least 3 sessions to trigger conversion drop logic
    for i in range(4):
        vid = f"V_L{i}"
        db_session.add(EventModel(event_id=f"el1_{i}", store_id="STORE_BLR_002", camera_id="c1", visitor_id=vid, event_type="ENTRY", timestamp=live_time, confidence=0.95, is_staff=False))
        db_session.add(EventModel(event_id=f"el2_{i}", store_id="STORE_BLR_002", camera_id="c3", visitor_id=vid, event_type="BILLING_QUEUE_JOIN", timestamp=live_time, zone_id="BILLING_ZONE", confidence=0.95, is_staff=False))
        db_session.add(EventModel(event_id=f"el3_{i}", store_id="STORE_BLR_002", camera_id="c1", visitor_id=vid, event_type="EXIT", timestamp=live_time, confidence=0.95, is_staff=False))

    db_session.commit()

    anomalies = get_store_anomalies(db_session, "STORE_BLR_002")
    conv_anom = [a for a in anomalies if a["anomaly_type"] == "CONVERSION_DROP"]

    assert len(conv_anom) == 1
    assert conv_anom[0]["severity"] == "CRITICAL"
    assert "friction" in conv_anom[0]["suggested_action"].lower()

    app.metrics._POS_TRANSACTIONS_CACHE = []
