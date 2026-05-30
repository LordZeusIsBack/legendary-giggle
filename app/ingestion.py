# PROMPT: Create the event ingestion module (ingestion.py) for the Retail Store Intelligence platform. It must handle bulk ingestion of up to 500 events, perform validation per event, deduplicate idempotently by event_id, and support partial success by ingesting valid events and reporting failures.
# CHANGES MADE: Implemented bulk ingest controller with Pydantic batch size constraints (<500), batch-level internal deduplication, DB-level existence checks for idempotent skipping, bulk insert via SQLAlchemy, and a detailed response structure specifying counts of succeeded/failed events and exact errors.

import logging
from typing import List, Dict, Any, Tuple
from sqlalchemy.orm import Session
from app.models import RetailEvent, EventModel

logger = logging.getLogger("EventIngest")

def ingest_events_batch(db: Session, raw_events: List[Dict[str, Any]]) -> Tuple[int, List[Dict[str, Any]], int]:
    """
    Validates, deduplicates, and ingests a batch of retail events.
    Supports partial success: valid events are written, invalid ones are recorded.
    Returns (success_count, errors_list, duplicate_count).
    """
    if len(raw_events) > 500:
        raise ValueError("Batch size exceeds maximum limit of 500 events.")

    valid_models: List[EventModel] = []
    errors: List[Dict[str, Any]] = []
    seen_ids_in_batch = set()
    duplicate_count = 0

    # 1. Parse and validate each event
    for idx, raw_event in enumerate(raw_events):
        try:
            # Validate with Pydantic
            pydantic_event = RetailEvent(**raw_event)
            e_id = pydantic_event.event_id

            # Deduplicate within the current batch
            if e_id in seen_ids_in_batch:
                duplicate_count += 1
                continue

            seen_ids_in_batch.add(e_id)
            valid_models.append(pydantic_event.to_sqlalchemy())
        except Exception as e:
            errors.append({
                "index": idx,
                "event_id": raw_event.get("event_id", "unknown"),
                "error": str(e)
            })

    if not valid_models:
        return 0, errors, duplicate_count

    # 2. Idempotent Deduplication against Database
    # Query database for existing event_ids in this batch
    event_ids_to_check = [m.event_id for m in valid_models]
    existing_events = db.query(EventModel.event_id).filter(
        EventModel.event_id.in_(event_ids_to_check)
    ).all()
    existing_ids = {e[0] for e in existing_events}

    # Filter out existing events
    final_models_to_insert = []
    for model in valid_models:
        if model.event_id in existing_ids:
            duplicate_count += 1
        else:
            final_models_to_insert.append(model)

    # 3. Bulk insert to SQLite
    if final_models_to_insert:
        try:
            db.bulk_save_objects(final_models_to_insert)
            db.commit()
            success_count = len(final_models_to_insert)
            logger.info(f"Ingested {success_count} events (skipped {duplicate_count} duplicates, {len(errors)} errors)")
        except Exception as e:
            db.rollback()
            logger.error(f"Failed bulk save: {e}")
            raise e
    else:
        success_count = 0

    return success_count, errors, duplicate_count
