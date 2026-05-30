# Apex Retail Store Intelligence Platform

A production-ready, high-throughput, and containerized physical store analytics platform that processes raw CCTV footage into real-time operational insights. 

Using **YOLOv8 + ByteTrack + Custom spatial-temporal Re-ID**, the pipeline generates event streams (such as Entry, Exit, Zone transitions, Dwell times, Queue depth, and Queue abandonment) to measure offline customer funnels and conversion rates as accurately as e-commerce websites.

---

## 🚀 Quickstart (Setup in 5 Commands)

Get the entire containerized platform, ingestion API, SQLite store, live metrics engine, and Streamlit dashboard running in exactly **5 commands**:

```bash
# 1. Clone the repository
git clone <your-repo-link> retail-intelligence && cd retail-intelligence

# 2. Start the API and Dashboard container services
docker compose up --build -d

# 3. Verify health status of the services
curl http://localhost:8000/health

# 4. Stream simulated real-time CCTV events into the ingestion pipeline
docker compose exec api python pipeline/detect.py --simulate --store STORE_BLR_002

# 5. Open your browser and view the live dashboard updating in real-time!
# Streamlit Web UI: http://localhost:8501
```

---

## 📹 Running the Detection & Tracking Pipeline

The detection pipeline is designed to be highly robust and versatile, supporting two modes of execution:

### 1. Processing Raw CCTV Videos (Model Mode)
To run YOLOv8 object detection + ByteTrack trajectory tracking + custom Re-ID on actual camera footage, execute the script specifying the video path, store, and camera ID:

```bash
python pipeline/detect.py \
  --layout store_layout.json \
  --api http://localhost:8000/events/ingest \
  --video path/to/cctv_clip.mp4 \
  --store STORE_BLR_002 \
  --camera CAM_FLOOR_01
```
*Note: If no GPU is available, the pipeline automatically falls back to CPU inference. Bounding boxes are processed, mapped to coordinate polygons defined in `store_layout.json`, and events are POSTed to the backend.*

### 2. Simulated CCTV Event Stream (Real-Time Mode)
If running in a headless environment, or if you do not have physical video clips on disk, you can run the pipeline in **real-time simulation mode**:

```bash
python pipeline/detect.py --simulate --store STORE_BLR_002
```
This runs a highly sophisticated, multi-threaded retail behavioral simulator that models:
- **Group Entries**: Spawns groups of 2-4 customers walking in together.
- **Staff Movement Heuristics**: Staff roam the store continuously for hours, visiting multiple zones without checking out.
- **Re-entry**: Customers stepping outside and re-entering within 5 minutes are mapped to their historical `visitor_id` and emit a `REENTRY` event.
- **Queue Buildup & Abandonment**: Simulates billing queue forming and dispersals, with a 25% queue abandonment rate.
- **Zero-traffic windows**: Random empty periods to ensure zero-division safety.

---

## 📊 Accessing the Interfaces

Once `docker compose up` starts:
- **FastAPI Core Service**: `http://localhost:8000` (Swagger Docs available at `http://localhost:8000/docs`).
- **Live Streamlit Dashboard**: `http://localhost:8501` (Polls the API every 3s to reflect live events).

---

## 🧪 Running Local Tests & Measuring Coverage

Our test suite guarantees **86% code coverage**, with extensive tests validating critical analytical flows and all required business edge cases (empty store, all-staff clips, zero purchases, and re-entry).

To run the tests and generate a coverage report:
```bash
# 1. Install dependencies locally
pip install -r requirements.txt

# 2. Run the test suite with coverage reporting
pytest --cov=app --cov-report=term-missing
```

---

## 📁 Repository Structure

```
/store-intelligence/
├── app/
│   ├── main.py             # FastAPI entrypoint, logging middleware, 503 handlers
│   ├── models.py           # SQLAlchemy DB models & Pydantic v2 event validation
│   ├── database.py         # SQLAlchemy connection pool, optimized SQLite with WAL
│   ├── ingestion.py        # High-throughput batch ingest and idempotency checks
│   ├── metrics.py          # Real-time metrics calculations (Unique Visitors, Conversions)
│   ├── funnel.py           # Session-based customer conversion funnel
│   ├── anomalies.py        # Active anomaly detection triggers
│   └── health.py           # Database status & stale camera feed diagnostics
├── pipeline/
│   ├── detect.py           # YOLOv8 tracking loop & real-time behavioral simulator
│   ├── tracker.py          # Spatial-temporal Re-ID, staff uniforms, and zone polygon matching
│   ├── emit.py             # Event buffers, Pydantic emission checks, and POST retries
│   └── run.sh              # One command to start simulation pipeline
├── dashboard/
│   └── app.py              # Interactive real-time Streamlit dashboard
├── tests/
│   ├── test_pipeline.py    # Bounding box polygons, Re-ID, and schema verification
│   ├── test_metrics.py     # Edge case verification (empty store, all-staff, zero purchase)
│   ├── test_anomalies.py   # Spikes, dead zones, and conversion drop alerts
│   └── test_api.py         # FastAPI TestClient endpoint integration tests
├── docs/
│   ├── DESIGN.md           # DECISION log, flow diagrams, and architectural details
│   └── CHOICES.md          # Multi-model comparisons & API architectural reasoning
├── Dockerfile.api          # Self-contained uvicorn server image
├── Dockerfile.dashboard    # Optimized Streamlit dashboard image
├── docker-compose.yml      # Orchestrates API, Streamlit, and volume persistence
├── store_layout.json       # Polygons, SKU mappings, and store coverage configs
├── pos_transactions.csv    # POS Transaction data mapping conversions
└── requirements.txt        # High-level pinned python package dependencies
```
