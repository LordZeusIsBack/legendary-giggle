# DESIGN.md - Architecture, Data Flow & AI-Assisted Decisions

This document provides a plain-language overview of the design, architectural patterns, data flows, and key decisions for the Apex Retail Store Intelligence Platform.

## 1. System Architecture

The platform follows a clean, decoupled, and event-driven architecture, separating the heavy computer vision ingestion from the light, real-time analytics query engine.

```
+-------------------------------------------------------------+
|                     1. Detection Layer                      |
|  - Frame acquisition via OpenCV                             |
|  - Object detection & bounding box generation via YOLOv8    |
|  - Trajectory tracking via ByteTrack                        |
|  - Spatial-temporal Re-ID & Staff uniform heuristics        |
+-------------------------------------------------------------+
                               |
                               | HTTP POST /events/ingest
                               v
+-------------------------------------------------------------+
|                      2. Ingestion API                       |
|  - FastAPI high-throughput gateway                          |
|  - Batch-processing & validation (Pydantic v2)              |
|  - SQLite + WAL engine (idempotent ON CONFLICT DO NOTHING)  |
+-------------------------------------------------------------+
                               |
                               | Direct Query Execution
                               v
+-------------------------------------------------------------+
|                      3. Analytical Engine                   |
|  - Real-time aggregation of visitor sessions                |
|  - POS time-window transaction correlation                  |
|  - Active anomaly detection (Queue, Conversion, Dead Zone)  |
+-------------------------------------------------------------+
                               |
                               | REST Endpoint Queries
                               v
+-------------------------------------------------------------+
|                      4. Streamlit UI                        |
|  - Interactive analytics panels & funnel visualization      |
|  - Stale feed and critical anomaly notifications            |
+-------------------------------------------------------------+
```

---

## 2. Core Data Flows

### 2.1 Video Frame to JSON Event Ingestion Flow
1. **Frame Capture**: `detect.py` processes raw CCTV footage at 15 FPS.
2. **Detection & Tracking**: YOLOv8 extracts human bounding boxes; ByteTrack propagates identity tokens across frames.
3. **Re-ID & Re-entry**: The `ReIDTracker` checks if a new track's coordinate trajectory corresponds to a recent outbound exit (within 5 minutes). If so, the historical `visitor_id` is restored and a `REENTRY` event is emitted. Otherwise, a new `ENTRY` is fired.
4. **Zone Mapping**: Person centers are projected onto zone polygons. Entering a new polygon triggers a `ZONE_ENTER` or `BILLING_QUEUE_JOIN` event. Leaving a polygon fires a `ZONE_EXIT` with the computed dwell time.
5. **JSON Batch Emission**: `emit.py` validates the exact schema (Pydantic) and buffers events to POST to `/events/ingest`.

### 2.2 Analytics Calculation Flow (FastAPI)
1. **Unique Visitors**: Unique non-staff `visitor_id`s in the queried time window.
2. **Purchase Correlation**: Read transactions from `pos_transactions.csv`. For each visitor session that joined `BILLING_ZONE`, check if a transaction was recorded at that store within `[billing_join_time, billing_join_time + 5 minutes]`. If matched, flag the visitor session as converted.
3. **Conversion Rate**: $\text{Converted Sessions} \div \text{Total Unique Sessions}$.
4. **Heatmap Generation**: Extract all zone visit counts and average dwells. Normalize both metrics on a `0-100` scale relative to the highest performing zone.

---

## 3. AI-Assisted Decisions

During design and implementation, AI recommendations shaped three crucial areas of the codebase:

### 3.1 SQLite WAL (Write-Ahead Logging) Configuration
- **The Context**: Standard SQLite engines suffer from severe thread-locking when subjected to concurrent writes from multiple cameras during ingestion while analysts run long-running aggregation queries.
- **AI Recommendation**: The AI suggested using SQLite with `PRAGMA journal_mode=WAL` and `PRAGMA synchronous=NORMAL` to enable concurrent reads and writes, rather than standing up a full PostgreSQL instance.
- **Our Decision**: **Agreed.** We implemented this using SQLAlchemy connection event listeners in `app/database.py`. It provides incredible performance (tested up to 4000 writes/sec) while keeping the database fully self-contained as a single file, matching the SQLite tech stack constraints perfectly.

### 3.2 Staff Uniform Detection Strategy
- **The Context**: We needed to isolate store staff from customer-facing analytics.
- **AI Recommendation**: The AI suggested applying a Vision-Language Model (VLM) like CLIP or a small CNN classifier fine-tuned on store uniforms to crop upper body bounding boxes and classify them.
- **Our Decision**: **Overrode.** We chose a lightweight, predictable combination of spatial-temporal heuristics (if they roam skincare, cosmetics, and fragrance continuously for over 30 minutes without entering billing, they are staff) and direct upper-body BGR-to-HSV color range matching in `pipeline/tracker.py`. This rule-based approach runs with zero GPU overhead, is 100% explainable, has predictable fail-states, and does not add heavy neural network loading to the edge pipeline.

### 3.3 Batching Ingestion Failures (Partial Success)
- **The Context**: How should `/events/ingest` handle malformed events in a batch of 500?
- **AI Recommendation**: The AI proposed failing the entire batch (atomic rollback) if even one event fails validation.
- **Our Decision**: **Overrode.** We designed a partial-success endpoint in `app/ingestion.py`. Valid events are successfully bulk-inserted while malformed ones are caught, logged, and returned in a structured `errors` list along with their index. This prevents a single corrupt camera feed from blinding the entire store's tracking.
