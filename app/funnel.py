# PROMPT: Create the funnel analysis engine (funnel.py) for the Retail Store Intelligence platform. It must compute the four sequential funnel stages: Entry -> Zone Visit -> Billing Queue -> Purchase. It must use sessions as the unit of analysis, prevent double-counting of visitors, and compute drop-offs and relative conversions.
# CHANGES MADE: Developed get_store_funnel method that aggregates events into visitor sessions, queries POS records, applies 5-minute window correlation for checkout, and returns stage counts, transition percentages, and relative drop-offs.

import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from app.models import EventModel
from app.metrics import get_store_sessions, load_pos_transactions, calculate_conversion_rate

logger = logging.getLogger("StoreFunnel")

def get_store_funnel(db: Session, store_id: str, start_time: Optional[str] = None, end_time: Optional[str] = None) -> Dict[str, Any]:
    """
    Computes conversion funnel: Entry -> Zone Visit -> Billing Queue -> Purchase.
    Uses sessions as the analysis unit, guaranteeing that re-entries don't double count.
    """
    if not end_time:
        end_time = datetime.now(timezone.utc).isoformat()
    if not start_time:
        start_time = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()

    sessions = get_store_sessions(db, store_id, start_time, end_time)
    pos_txns = load_pos_transactions()

    # Stage counts
    count_entry = len(sessions)
    count_zone_visit = 0
    count_billing_queue = 0
    count_purchase = 0

    # Match conversion window
    store_txns = [t for t in pos_txns if t["store_id"] == store_id]
    tx_times = []
    for t in store_txns:
        try:
            t_dt = datetime.fromisoformat(t["timestamp"].replace("Z", "+00:00"))
            tx_times.append(t_dt)
        except Exception:
            continue

    for s in sessions:
        # 1. Entry: Every session counts as an entry

        # 2. Zone Visit: Had a visit to any zone other than BILLING_ZONE
        shopping_zones = s["zones_visited"] - {"BILLING_ZONE"}
        has_zone_visit = len(shopping_zones) > 0
        if has_zone_visit:
            count_zone_visit += 1

        # 3. Billing Queue: Joined the billing zone queue
        has_billing_queue = len(s["billing_visits"]) > 0
        if has_billing_queue:
            count_billing_queue += 1

        # 4. Purchase: Visited billing and correlated with POS txn within 5 min window
        if has_billing_queue:
            converted = False
            for b_time in s["billing_visits"]:
                try:
                    b_dt = datetime.fromisoformat(b_time.replace("Z", "+00:00"))
                    for tx_dt in tx_times:
                        if b_dt <= tx_dt <= b_dt + timedelta(minutes=5):
                            converted = True
                            break
                    if converted:
                        break
                except Exception:
                    continue
            if converted:
                count_purchase += 1

    # Formulate funnel stages with transition metrics
    stages = [
        {
            "stage_id": "ENTRY",
            "stage_name": "Store Entry",
            "count": count_entry,
            "conversion_rate": 1.0,
            "dropoff_rate": 0.0
        },
        {
            "stage_id": "ZONE_VISIT",
            "stage_name": "Product Zone Visit",
            "count": count_zone_visit,
            "conversion_rate": round(count_zone_visit / count_entry, 4) if count_entry > 0 else 0.0,
            "dropoff_rate": round((count_entry - count_zone_visit) / count_entry, 4) if count_entry > 0 else 0.0
        },
        {
            "stage_id": "BILLING_QUEUE",
            "stage_name": "Billing Queue",
            "count": count_billing_queue,
            "conversion_rate": round(count_billing_queue / count_entry, 4) if count_entry > 0 else 0.0,
            "dropoff_rate": round((count_zone_visit - count_billing_queue) / count_zone_visit, 4) if count_zone_visit > 0 else 0.0
        },
        {
            "stage_id": "PURCHASE",
            "stage_name": "Completed Purchase",
            "count": count_purchase,
            "conversion_rate": round(count_purchase / count_entry, 4) if count_entry > 0 else 0.0,
            "dropoff_rate": round((count_billing_queue - count_purchase) / count_billing_queue, 4) if count_billing_queue > 0 else 0.0
        }
    ]

    return {
        "store_id": store_id,
        "sample_period_start": start_time,
        "sample_period_end": end_time,
        "total_sessions": count_entry,
        "funnel_stages": stages
    }
