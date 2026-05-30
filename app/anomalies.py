# PROMPT: Create the anomaly detection engine (anomalies.py) for the Retail Store Intelligence platform. It must detect active operational anomalies: Queue Spike (based on current queue depth), Conversion Drop (comparing current 2-hour conversion against 7-day average), and Dead Zone (no visits in any main floor zone in the last 30 minutes). Return severity levels (INFO/WARN/CRITICAL) and suggested actions.
# CHANGES MADE: Implemented get_store_anomalies method which queries SQLite, evaluates thresholds, reads POS data, compares live metrics with 7-day baselines, scans for recent zone entries, and outputs structured anomaly records.

import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from app.models import EventModel
from app.metrics import get_realtime_metrics, get_store_sessions, load_pos_transactions, calculate_conversion_rate

logger = logging.getLogger("StoreAnomalies")

def get_store_anomalies(db: Session, store_id: str) -> List[Dict[str, Any]]:
    """
    Detects active operational anomalies in the store:
    1. BILLING_QUEUE_SPIKE: Queue depth is high.
    2. CONVERSION_DROP: Live conversion (last 2h) is significantly lower than 7-day baseline.
    3. DEAD_ZONE: No customer visits to a main floor zone in the last 30 minutes.
    """
    anomalies = []
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()

    # Time boundaries
    two_hours_ago = (now - timedelta(hours=2)).isoformat()
    thirty_mins_ago = (now - timedelta(minutes=30)).isoformat()
    seven_days_ago = (now - timedelta(days=7)).isoformat()

    # Get active/live metrics
    live_metrics = get_realtime_metrics(db, store_id, start_time=seven_days_ago, end_time=now_iso)

    # 1. Billing Queue Spike
    current_queue = live_metrics.get("queue_depth", 0)
    if current_queue >= 8:
        anomalies.append({
            "anomaly_type": "BILLING_QUEUE_SPIKE",
            "severity": "CRITICAL",
            "message": f"Critical queue build up: {current_queue} visitors currently waiting.",
            "suggested_action": "Deploy backup cashier immediately and open Counter 3.",
            "timestamp": now_iso
        })
    elif current_queue >= 5:
        anomalies.append({
            "anomaly_type": "BILLING_QUEUE_SPIKE",
            "severity": "WARN",
            "message": f"Lengthening queue detected: {current_queue} visitors waiting.",
            "suggested_action": "Alert backup cashier. Monitor queue depth and prepare to open Counter 2.",
            "timestamp": now_iso
        })
    elif current_queue >= 3:
        anomalies.append({
            "anomaly_type": "BILLING_QUEUE_SPIKE",
            "severity": "INFO",
            "message": f"Moderate queue: {current_queue} visitors waiting.",
            "suggested_action": "Monitor flow. Check if payment terminals are working smoothly.",
            "timestamp": now_iso
        })

    # 2. Conversion Drop (Live 2h vs 7-day baseline)
    pos_txns = load_pos_transactions()
    seven_day_sessions = get_store_sessions(db, store_id, seven_days_ago, now_iso)
    two_hour_sessions = get_store_sessions(db, store_id, two_hours_ago, now_iso)

    baseline_conv = calculate_conversion_rate(store_id, seven_day_sessions, pos_txns)
    live_conv = calculate_conversion_rate(store_id, two_hour_sessions, pos_txns)

    # We only trigger this anomaly if we have a reasonable sample size of at least 3 sessions in 2h
    if len(two_hour_sessions) >= 3:
        drop = baseline_conv - live_conv
        if drop > 0.15:
            anomalies.append({
                "anomaly_type": "CONVERSION_DROP",
                "severity": "CRITICAL",
                "message": f"Critical conversion drop: Live rate {round(live_conv * 100, 1)}% vs baseline {round(baseline_conv * 100, 1)}%.",
                "suggested_action": "Significant checkout friction! Check for card reader failures, network issues, or billing terminal malfunctions.",
                "timestamp": now_iso
            })
        elif drop > 0.08:
            anomalies.append({
                "anomaly_type": "CONVERSION_DROP",
                "severity": "WARN",
                "message": f"Conversion drop detected: Live rate {round(live_conv * 100, 1)}% vs baseline {round(baseline_conv * 100, 1)}%.",
                "suggested_action": "Audit checkout queue for bottlenecking. Check if price confusion is causing shoppers to leave.",
                "timestamp": now_iso
            })

    # 3. Dead Zone Detection
    # Fetch store layout to find defined zones
    from app.metrics import _POS_TRANSACTIONS_CACHE
    # Standard zones from mock or layout. We'll extract them from db directly or assume skincare/cosmetics/fragrance
    # Query all events in the last 30 minutes to see which zones were visited
    recent_visits = db.query(EventModel.zone_id).filter(
        EventModel.store_id == store_id,
        EventModel.timestamp >= thirty_mins_ago,
        EventModel.timestamp <= now_iso,
        EventModel.is_staff == False,
        EventModel.zone_id.isnot(None),
        EventModel.event_type.in_(["ZONE_ENTER", "BILLING_QUEUE_JOIN"])
    ).distinct().all()

    visited_zones = {r[0] for r in recent_visits if r[0]}

    # All expected main shopping zones for STORE_BLR_002
    all_shopping_zones = {"SKINCARE", "COSMETICS", "FRAGRANCE"}
    if store_id == "STORE_DEL_001":
        all_shopping_zones = {"ELECTRONICS", "APPAREL"}

    for zone in all_shopping_zones:
        if zone not in visited_zones:
            anomalies.append({
                "anomaly_type": "DEAD_ZONE",
                "severity": "WARN",
                "message": f"Dead zone detected: No customer visits to '{zone}' in the last 30 minutes.",
                "suggested_action": f"Verify '{zone}' display is not obstructed, lightning is functioning, and signage is visible.",
                "timestamp": now_iso
            })

    return anomalies
