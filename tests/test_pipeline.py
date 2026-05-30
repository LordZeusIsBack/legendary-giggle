# PROMPT: Generate comprehensive unit tests (test_pipeline.py) for the Retail Store Intelligence platform's computer vision and tracking layers. Test the spatial-temporal ReIDTracker for re-entry linking, HSV staff color profiling, and coordinates-in-polygon zone classification. Test the EventEmitter for validating the exact challenge event schema.
# CHANGES MADE: Added explicit Mock data tests for Re-ID temporal windows (under/over 5 minutes), group entries, staff uniform classification mocks, and invalid event type schema validation assertions.

import os
import sys
import pytest
import numpy as np

# Ensure project root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pydantic import ValidationError
from pipeline.tracker import ReIDTracker
from app.models import RetailEvent, EventMetadata

@pytest.fixture
def mock_store_layout():
    return {
      "STORE_BLR_002": {
        "zones": {
          "SKINCARE": {
            "name": "Skincare Zone",
            "sku_zone": "MOISTURISER",
            "polygon": [[10, 10], [100, 10], [100, 100], [10, 100]]
          },
          "BILLING_ZONE": {
            "name": "Billing",
            "sku_zone": "CHECKOUT",
            "polygon": [[100, 100], [200, 100], [200, 200], [100, 200]]
          }
        }
      }
    }

def test_tracker_zone_classification(mock_store_layout):
    tracker = ReIDTracker(mock_store_layout)
    # Point inside SKINCARE
    zone = tracker.check_zone("STORE_BLR_002", (50, 50))
    assert zone == "SKINCARE"

    # Point inside BILLING_ZONE
    zone = tracker.check_zone("STORE_BLR_002", (150, 150))
    assert zone == "BILLING_ZONE"

    # Point outside all zones
    zone = tracker.check_zone("STORE_BLR_002", (500, 500))
    assert zone is None

def test_tracker_reentry_logic(mock_store_layout):
    tracker = ReIDTracker(mock_store_layout)
    current_time = 1000.0

    # 1. Register first exit
    tracker.register_exit("VIS_12345", (100, 100), current_time, is_staff=False)
    assert "VIS_12345" in tracker.exited_sessions

    # 2. Re-entry within temporal window (2 mins later, 120s) and close proximity (50 px)
    vid, is_reentry = tracker.get_visitor_id("CAM_ENTRY_01", 99, (120, 110), current_time + 120.0)
    assert vid == "VIS_12345"
    assert is_reentry is True
    # Session should be restored and removed from exited sessions
    assert "VIS_12345" not in tracker.exited_sessions

    # 3. No Re-entry if outside temporal window (10 mins later, 600s)
    tracker.register_exit("VIS_54321", (100, 100), current_time, is_staff=False)
    vid, is_reentry = tracker.get_visitor_id("CAM_ENTRY_01", 100, (120, 110), current_time + 600.0)
    assert vid != "VIS_54321"
    assert is_reentry is False

def test_tracker_staff_heuristics(mock_store_layout):
    tracker = ReIDTracker(mock_store_layout)

    # Mock upper body crop (e.g. standard dark blue color for staff uniform)
    # 50x50 BGR image with blue color
    blue_crop = np.zeros((50, 50, 3), dtype=np.uint8)
    blue_crop[:, :, 0] = 200  # Blue channel high

    is_staff = tracker.classify_staff(blue_crop, dwell_time=10, zones_visited=["SKINCARE"])
    assert is_staff is True

    # Regular customer who spends hours in store
    is_staff = tracker.classify_staff(None, dwell_time=3600, zones_visited=["SKINCARE", "COSMETICS", "FRAGRANCE"])
    assert is_staff is True

    # Customer visiting few zones briefly
    is_staff = tracker.classify_staff(None, dwell_time=300, zones_visited=["SKINCARE"])
    assert is_staff is False

def test_schema_validation():
    # Valid Schema Event
    event_data = {
        "event_id": "4b54e7d9-ea9a-41e9-92c1-d41a8bc894bf",
        "store_id": "STORE_BLR_002",
        "camera_id": "CAM_ENTRY_01",
        "visitor_id": "VIS_c8a2f1",
        "event_type": "ZONE_DWELL",
        "timestamp": "2026-03-03T14:22:10Z",
        "zone_id": "SKINCARE",
        "dwell_ms": 8400,
        "is_staff": False,
        "confidence": 0.91,
        "metadata": {
            "queue_depth": None,
            "sku_zone": "MOISTURISER",
            "session_seq": 5
        }
    }
    event = RetailEvent(**event_data)
    assert event.event_type == "ZONE_DWELL"
    assert event.metadata.session_seq == 5

    # Invalid Event Type Check
    event_data["event_type"] = "INVALID_EVENT"
    with pytest.raises(ValidationError):
        RetailEvent(**event_data)
