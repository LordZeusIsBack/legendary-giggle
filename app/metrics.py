# PROMPT: Create the analytical metrics calculation module (metrics.py) for the Retail Store Intelligence platform. It must compute real-time metrics (Unique Visitors, Conversion Rate, Average Dwell, Queue Depth, Abandonment Rate) and normalized heatmaps (0-100 visit frequency and dwell) excluding staff, handle zero-purchase stores, and parse pos_transactions.csv for time-window conversion matching.
# CHANGES MADE: Developed clean SQLAlchemy queries for store metrics. Integrated CSV transaction parsing to correlate visitor billing times with purchase records using a 5-minute window. Added normalized heatmap calculations with a session-count data confidence flag.

import os
import csv
import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from sqlalchemy import func
from app.models import EventModel

logger = logging.getLogger("StoreMetrics")

# Cache POS transactions in memory to avoid repetitive disk reads
_POS_TRANSACTIONS_CACHE: List[Dict[str, Any]] = []

def load_pos_transactions(csv_path: str = "pos_transactions.csv") -> List[Dict[str, Any]]:
    global _POS_TRANSACTIONS_CACHE
    if _POS_TRANSACTIONS_CACHE:
        return _POS_TRANSACTIONS_CACHE

    transactions = []
    if not os.path.exists(csv_path):
        logger.warning(f"POS transactions file not found at {csv_path}")
        return []

    try:
        with open(csv_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                transactions.append({
                    "store_id": row["store_id"],
                    "transaction_id": row["transaction_id"],
                    "timestamp": row["timestamp"],
                    "basket_value_inr": float(row["basket_value_inr"])
                })
        _POS_TRANSACTIONS_CACHE = transactions
        logger.info(f"Loaded {len(transactions)} transactions into memory cache.")
    except Exception as e:
        logger.error(f"Error reading POS transactions CSV: {e}")

    return transactions

def get_store_sessions(db: Session, store_id: str, start_time: str, end_time: str) -> List[Dict[str, Any]]:
    """
    Extracts all events for a store in a window grouped by visitor_id.
    Filters out staff.
    """
    events = db.query(EventModel).filter(
        EventModel.store_id == store_id,
        EventModel.timestamp >= start_time,
        EventModel.timestamp <= end_time,
        EventModel.is_staff == False
    ).order_by(EventModel.timestamp).all()

    sessions: Dict[str, List[EventModel]] = {}
    for event in events:
        if event.visitor_id not in sessions:
            sessions[event.visitor_id] = []
        sessions[event.visitor_id].append(event)

    session_list = []
    for vid, evs in sessions.items():
        session_list.append({
            "visitor_id": vid,
            "events": evs,
            "start_time": evs[0].timestamp,
            "end_time": evs[-1].timestamp,
            "zones_visited": {e.zone_id for e in evs if e.zone_id},
            "billing_visits": [e.timestamp for e in evs if e.zone_id == "BILLING_ZONE" and e.event_type in ["ZONE_ENTER", "BILLING_QUEUE_JOIN"]],
            "billing_exits": [e.timestamp for e in evs if e.zone_id == "BILLING_ZONE" and e.event_type == "ZONE_EXIT"]
        })
    return session_list

def calculate_conversion_rate(store_id: str, sessions: List[Dict[str, Any]], pos_txns: List[Dict[str, Any]]) -> float:
    """
    Computes conversion rate using time-window POS transaction matching.
    A visitor session is converted if they entered the billing zone and a transaction
    occurred at the store in the subsequent 5 minutes (300 seconds).
    """
    if not sessions:
        return 0.0

    converted_visitors = set()
    store_txns = [t for t in pos_txns if t["store_id"] == store_id]

    # Convert txn timestamps to datetime objects
    tx_times = []
    for t in store_txns:
        try:
            t_dt = datetime.fromisoformat(t["timestamp"].replace("Z", "+00:00"))
            tx_times.append(t_dt)
        except Exception:
            continue

    for s in sessions:
        # Check if they had a billing zone interaction
        for b_time in s["billing_visits"]:
            try:
                b_dt = datetime.fromisoformat(b_time.replace("Z", "+00:00"))
                # Match against any transaction in [b_dt, b_dt + 5 minutes]
                for tx_dt in tx_times:
                    if b_dt <= tx_dt <= b_dt + timedelta(minutes=5):
                        converted_visitors.add(s["visitor_id"])
                        break
            except Exception:
                continue

    return len(converted_visitors) / len(sessions)

def get_realtime_metrics(db: Session, store_id: str, start_time: Optional[str] = None, end_time: Optional[str] = None) -> Dict[str, Any]:
    """
    Computes all standard metrics for a store.
    """
    # Default window: all-time or last 24 hours
    if not end_time:
        end_time = datetime.now(timezone.utc).isoformat()
    if not start_time:
        start_time = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()

    sessions = get_store_sessions(db, store_id, start_time, end_time)
    pos_txns = load_pos_transactions()

    # 1. Unique visitors
    unique_visitors = len(sessions)

    # 2. Conversion rate
    conversion_rate = calculate_conversion_rate(store_id, sessions, pos_txns)

    # 3. Average dwell per zone
    # Query ZONE_EXIT events to get final dwells, or DWELL events
    dwell_queries = db.query(
        EventModel.zone_id,
        func.avg(EventModel.dwell_ms)
    ).filter(
        EventModel.store_id == store_id,
        EventModel.timestamp >= start_time,
        EventModel.timestamp <= end_time,
        EventModel.is_staff == False,
        EventModel.zone_id.isnot(None),
        EventModel.event_type.in_(["ZONE_EXIT", "ZONE_DWELL"])
    ).group_by(EventModel.zone_id).all()

    avg_dwell_per_zone = {q[0]: round(q[1] / 1000, 1) for q in dwell_queries if q[0]}

    # 4. Queue Depth (number of non-staff currently in BILLING_ZONE)
    # We define active visitors as those who entered the billing zone and haven't exited
    active_in_billing = 0
    for s in sessions:
        # Check if their last billing action was an enter
        billing_actions = [e for e in s["events"] if e.zone_id == "BILLING_ZONE"]
        if billing_actions:
            last_action = billing_actions[-1]
            if last_action.event_type in ["ZONE_ENTER", "BILLING_QUEUE_JOIN", "ZONE_DWELL"]:
                active_in_billing += 1

    # Fallback to latest queue_depth from database
    if active_in_billing == 0:
        latest_queue_event = db.query(EventModel.queue_depth).filter(
            EventModel.store_id == store_id,
            EventModel.event_type == "BILLING_QUEUE_JOIN",
            EventModel.is_staff == False
        ).order_by(EventModel.timestamp.desc()).first()
        queue_depth = latest_queue_event[0] if latest_queue_event and latest_queue_event[0] else 0
    else:
        queue_depth = active_in_billing

    # 5. Abandonment rate
    queue_joins = db.query(EventModel).filter(
        EventModel.store_id == store_id,
        EventModel.timestamp >= start_time,
        EventModel.timestamp <= end_time,
        EventModel.event_type == "BILLING_QUEUE_JOIN",
        EventModel.is_staff == False
    ).count()

    queue_abandons = db.query(EventModel).filter(
        EventModel.store_id == store_id,
        EventModel.timestamp >= start_time,
        EventModel.timestamp <= end_time,
        EventModel.event_type == "BILLING_QUEUE_ABANDON",
        EventModel.is_staff == False
    ).count()

    abandonment_rate = queue_abandons / queue_joins if queue_joins > 0 else 0.0

    return {
        "store_id": store_id,
        "unique_visitors": unique_visitors,
        "conversion_rate": round(conversion_rate, 4),
        "avg_dwell_seconds_per_zone": avg_dwell_per_zone,
        "queue_depth": queue_depth,
        "abandonment_rate": round(abandonment_rate, 4)
    }

def get_heatmap_data(db: Session, store_id: str, start_time: Optional[str] = None, end_time: Optional[str] = None) -> Dict[str, Any]:
    """
    Computes zone popularity (visit frequency) and average dwell, normalized 0-100.
    """
    if not end_time:
        end_time = datetime.now(timezone.utc).isoformat()
    if not start_time:
        start_time = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()

    sessions = get_store_sessions(db, store_id, start_time, end_time)
    session_count = len(sessions)
    data_confidence = session_count >= 20

    # Get visit counts per zone
    visits_per_zone = db.query(
        EventModel.zone_id,
        func.count(EventModel.event_id)
    ).filter(
        EventModel.store_id == store_id,
        EventModel.timestamp >= start_time,
        EventModel.timestamp <= end_time,
        EventModel.is_staff == False,
        EventModel.zone_id.isnot(None),
        EventModel.event_type.in_(["ZONE_ENTER", "BILLING_QUEUE_JOIN"])
    ).group_by(EventModel.zone_id).all()

    # Get average dwell per zone in ms
    dwell_per_zone = db.query(
        EventModel.zone_id,
        func.avg(EventModel.dwell_ms)
    ).filter(
        EventModel.store_id == store_id,
        EventModel.timestamp >= start_time,
        EventModel.timestamp <= end_time,
        EventModel.is_staff == False,
        EventModel.zone_id.isnot(None),
        EventModel.event_type.in_(["ZONE_EXIT", "ZONE_DWELL"])
    ).group_by(EventModel.zone_id).all()

    visit_dict = {z: count for z, count in visits_per_zone if z}
    dwell_dict = {z: float(dwell) for z, dwell in dwell_per_zone if z}

    max_visits = max(visit_dict.values()) if visit_dict else 1
    max_dwell = max(dwell_dict.values()) if dwell_dict else 1

    heatmap = {}
    # Combine zones
    all_zones = set(visit_dict.keys()).union(dwell_dict.keys())
    for zone in all_zones:
        visits = visit_dict.get(zone, 0)
        dwell = dwell_dict.get(zone, 0.0)

        # Normalize 0-100
        popularity_score = round((visits / max_visits) * 100)
        dwell_score = round((dwell / max_dwell) * 100)

        heatmap[zone] = {
            "visit_count": visits,
            "avg_dwell_ms": round(dwell),
            "popularity_score": popularity_score,
            "dwell_score": dwell_score
        }

    return {
        "store_id": store_id,
        "data_confidence": data_confidence,
        "session_count": session_count,
        "heatmap": heatmap
    }
