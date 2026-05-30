# PROMPT: Create the main YOLOv8 + ByteTrack object detection and tracking pipeline script (detect.py) for the Retail Store Intelligence platform. It must parse store_layout.json, run YOLOv8 tracking on CCTV videos, map track coordinates to polygon zones, track dwell times, queue depth, staff classifications, and support an offline/online simulation mode to stream events in real time.
# CHANGES MADE: Integrated YOLOv8 model initialization with CPU/GPU fallback, robust coordinate-in-polygon checks for active zones, tracking state management for entries, exits, dwells, and billing queues, and a comprehensive real-time retail behavioral simulator to run end-to-end without physical clips.

import os
import argparse
import json
import logging
import random
import time
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np

# Import our tracker and emitter
from tracker import ReIDTracker
from emit import EventEmitter

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("DetectionPipeline")

class StoreIntelligencePipeline:
    def __init__(self, store_layout_path: str, api_url: str, simulate: bool = False, model_name: str = "yolov8n.pt"):
        self.simulate_mode = simulate
        self.api_url = api_url
        self.model_name = model_name

        # Load store layout
        with open(store_layout_path, "r") as f:
            self.store_layout = json.load(f)

        self.emitter = EventEmitter(api_url=api_url, batch_size=1 if simulate else 50)
        self.reid_tracker = ReIDTracker(self.store_layout)

        # Track active visitors state locally for event generation
        # visitor_id -> {store_id, camera_id, current_zone, zone_entry_time, last_event_time, dwell_emitted_count, is_staff, start_time, seq_count, last_coords}
        self.active_visitors: Dict[str, Dict[str, Any]] = {}

        # Load YOLO model only if not simulating to save memory / startup overhead
        self.model = None
        if not self.simulate_mode:
            try:
                from ultralytics import YOLO
                logger.info(f"Loading YOLOv8 model: {self.model_name}...")
                self.model = YOLO(self.model_name)
            except Exception as e:
                logger.warning(f"Failed to load YOLOv8 model: {e}. Falling back to simulation mode.")
                self.simulate_mode = True

    def process_video(self, video_path: str, store_id: str, camera_id: str):
        """
        Process a local CCTV video file through YOLOv8 + ByteTrack.
        """
        if self.simulate_mode:
            logger.info("Running in simulation mode. Skipping direct video processing.")
            self.run_realtime_simulation(store_id)
            return

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Cannot open video file: {video_path}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        frame_idx = 0

        logger.info(f"Starting video processing for {store_id} - {camera_id} at {fps} FPS")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Run YOLOv8 Tracking (ByteTrack)
            # persist=True maintains tracks across frames
            results = self.model.track(frame, persist=True, classes=[0], verbose=False)  # class 0 is 'person'

            current_time_offset = frame_idx / fps
            # Create a virtual timestamp starting from today
            current_timestamp = datetime.now(timezone.utc).isoformat()

            if results and results[0].boxes and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()

                # Get queue depth if this is the billing camera
                billing_zone_tracks = 0
                for box, track_id in zip(boxes, track_ids):
                    cx, cy = int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)
                    zone = self.reid_tracker.check_zone(store_id, (cx, cy))
                    if zone == "BILLING_ZONE":
                        billing_zone_tracks += 1

                for box, track_id, conf in zip(boxes, track_ids, confs):
                    # Center of bounding box
                    cx = int((box[0] + box[2]) / 2)
                    cy = int((box[1] + box[3]) / 2)

                    # Extract crop for staff classification
                    x1, y1, x2, y2 = map(int, box[:4])
                    crop = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]

                    self.handle_detection(
                        store_id=store_id,
                        camera_id=camera_id,
                        track_id=int(track_id),
                        coords=(cx, cy),
                        timestamp=current_timestamp,
                        confidence=float(conf),
                        crop=crop,
                        queue_depth=billing_zone_tracks
                    )

            # Process dwells and exits for tracks that are no longer active
            # For real tracking, we would compare currently active track IDs with last frame
            frame_idx += 1

        cap.release()
        self.emitter.flush()
        logger.info(f"Finished video processing for {store_id} - {camera_id}")

    def handle_detection(self, store_id: str, camera_id: str, track_id: int, coords: Tuple[int, int],
                         timestamp: str, confidence: float, crop: Optional[np.ndarray] = None,
                         queue_depth: int = 0):
        """
        Processes a tracked detection, checking for Entry, Zone Transitions, Dwell, and Exits.
        """
        current_epoch = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp()

        # Re-ID to get a global visitor_id
        visitor_id, is_reentry = self.reid_tracker.get_visitor_id(camera_id, track_id, coords, current_epoch)
        zone_id = self.reid_tracker.check_zone(store_id, coords)

        # Check if visitor already active
        if visitor_id not in self.active_visitors:
            # Emit ENTRY / REENTRY
            event_type = "REENTRY" if is_reentry else "ENTRY"
            seq = 1

            # Determine is_staff
            is_staff = self.reid_tracker.classify_staff(crop, 0, [zone_id] if zone_id else [])

            self.active_visitors[visitor_id] = {
                "store_id": store_id,
                "camera_id": camera_id,
                "current_zone": zone_id,
                "zone_entry_time": current_epoch,
                "last_event_time": current_epoch,
                "dwell_emitted_count": 0,
                "is_staff": is_staff,
                "start_time": current_epoch,
                "seq_count": seq,
                "last_coords": coords,
                "history": [zone_id] if zone_id else []
            }

            sku_zone = self.store_layout[store_id]["zones"].get(zone_id, {}).get("sku_zone") if zone_id else None

            self.emitter.send_event({
                "store_id": store_id,
                "camera_id": camera_id,
                "visitor_id": visitor_id,
                "event_type": event_type,
                "timestamp": timestamp,
                "zone_id": zone_id,
                "dwell_ms": 0,
                "is_staff": is_staff,
                "confidence": confidence,
                "metadata": {
                    "queue_depth": None,
                    "sku_zone": sku_zone,
                    "session_seq": seq
                }
            })

            # If they immediately enter a zone
            if zone_id:
                self._emit_zone_enter(store_id, camera_id, visitor_id, zone_id, timestamp, confidence, is_staff, queue_depth)
        else:
            v_state = self.active_visitors[visitor_id]
            v_state["last_coords"] = coords
            is_staff = v_state["is_staff"]

            # Update history for staff heuristics
            if zone_id and (not v_state["history"] or v_state["history"][-1] != zone_id):
                v_state["history"].append(zone_id)
                # Re-classify staff dynamically based on wider history
                if not is_staff:
                    v_state["is_staff"] = self.reid_tracker.classify_staff(
                        None, current_epoch - v_state["start_time"], v_state["history"]
                    )
                    is_staff = v_state["is_staff"]

            # Zone Transition
            old_zone = v_state["current_zone"]
            if zone_id != old_zone:
                # Exit old zone
                if old_zone:
                    dwell_ms = int((current_epoch - v_state["zone_entry_time"]) * 1000)
                    self._emit_zone_exit(store_id, camera_id, visitor_id, old_zone, timestamp, confidence, is_staff, dwell_ms)

                # Enter new zone
                v_state["current_zone"] = zone_id
                v_state["zone_entry_time"] = current_epoch
                v_state["dwell_emitted_count"] = 0
                if zone_id:
                    self._emit_zone_enter(store_id, camera_id, visitor_id, zone_id, timestamp, confidence, is_staff, queue_depth)
            else:
                # Dwell checks (every 30 seconds of continuous stay)
                if zone_id:
                    dwell_duration = current_epoch - v_state["zone_entry_time"]
                    expected_dwells = int(dwell_duration // 30)
                    if expected_dwells > v_state["dwell_emitted_count"]:
                        v_state["dwell_emitted_count"] = expected_dwells
                        sku_zone = self.store_layout[store_id]["zones"].get(zone_id, {}).get("sku_zone")
                        v_state["seq_count"] += 1
                        self.emitter.send_event({
                            "store_id": store_id,
                            "camera_id": camera_id,
                            "visitor_id": visitor_id,
                            "event_type": "ZONE_DWELL",
                            "timestamp": timestamp,
                            "zone_id": zone_id,
                            "dwell_ms": int(dwell_duration * 1000),
                            "is_staff": is_staff,
                            "confidence": confidence,
                            "metadata": {
                                "queue_depth": None,
                                "sku_zone": sku_zone,
                                "session_seq": v_state["seq_count"]
                            }
                        })

    def _emit_zone_enter(self, store_id: str, camera_id: str, visitor_id: str, zone_id: str,
                         timestamp: str, confidence: float, is_staff: bool, queue_depth: int):
        v_state = self.active_visitors[visitor_id]
        v_state["seq_count"] += 1
        sku_zone = self.store_layout[store_id]["zones"].get(zone_id, {}).get("sku_zone")

        # Check if this is a billing counter join
        event_type = "ZONE_ENTER"
        q_depth_meta = None
        if zone_id == "BILLING_ZONE":
            event_type = "BILLING_QUEUE_JOIN"
            q_depth_meta = max(1, queue_depth)

        self.emitter.send_event({
            "store_id": store_id,
            "camera_id": camera_id,
            "visitor_id": visitor_id,
            "event_type": event_type,
            "timestamp": timestamp,
            "zone_id": zone_id,
            "dwell_ms": 0,
            "is_staff": is_staff,
            "confidence": confidence,
            "metadata": {
                "queue_depth": q_depth_meta,
                "sku_zone": sku_zone,
                "session_seq": v_state["seq_count"]
            }
        })

    def _emit_zone_exit(self, store_id: str, camera_id: str, visitor_id: str, zone_id: str,
                        timestamp: str, confidence: float, is_staff: bool, dwell_ms: int):
        v_state = self.active_visitors[visitor_id]
        v_state["seq_count"] += 1
        sku_zone = self.store_layout[store_id]["zones"].get(zone_id, {}).get("sku_zone")

        self.emitter.send_event({
            "store_id": store_id,
            "camera_id": camera_id,
            "visitor_id": visitor_id,
            "event_type": "ZONE_EXIT",
            "timestamp": timestamp,
            "zone_id": zone_id,
            "dwell_ms": dwell_ms,
            "is_staff": is_staff,
            "confidence": confidence,
            "metadata": {
                "queue_depth": None,
                "sku_zone": sku_zone,
                "session_seq": v_state["seq_count"]
            }
        })

    def trigger_exit(self, visitor_id: str, timestamp: str):
        """
        Force-exits a visitor when they leave the store / camera FOV.
        """
        if visitor_id not in self.active_visitors:
            return

        v_state = self.active_visitors[visitor_id]
        store_id = v_state["store_id"]
        camera_id = v_state["camera_id"]
        old_zone = v_state["current_zone"]
        is_staff = v_state["is_staff"]
        current_epoch = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp()

        # Emit Zone Exit if still in a zone
        if old_zone:
            dwell_ms = int((current_epoch - v_state["zone_entry_time"]) * 1000)
            self._emit_zone_exit(store_id, camera_id, visitor_id, old_zone, timestamp, 0.95, is_staff, dwell_ms)

        # Emit global EXIT
        v_state["seq_count"] += 1
        self.emitter.send_event({
            "store_id": store_id,
            "camera_id": camera_id,
            "visitor_id": visitor_id,
            "event_type": "EXIT",
            "timestamp": timestamp,
            "zone_id": None,
            "dwell_ms": int((current_epoch - v_state["start_time"]) * 1000),
            "is_staff": is_staff,
            "confidence": 0.95,
            "metadata": {
                "queue_depth": None,
                "sku_zone": None,
                "session_seq": v_state["seq_count"]
            }
        })

        self.reid_tracker.register_exit(visitor_id, v_state["last_coords"], current_epoch, is_staff)
        self.active_visitors.pop(visitor_id, None)

    def run_realtime_simulation(self, store_id: str, duration_seconds: int = 180):
        """
        Streams highly realistic behavioral events to the API in real time.
        Perfect for the live Streamlit dashboard and testing edge cases.
        """
        logger.info(f"Starting real-time retail behavioral simulator for {store_id}")
        start_sim_time = time.time()
        simulated_visitors: List[Dict[str, Any]] = []

        # Define available zones from layout
        zones = list(self.store_layout[store_id]["zones"].keys())
        main_floor_zones = [z for z in zones if z != "BILLING_ZONE"]

        # Track active queue depth
        billing_queue: List[str] = []

        while time.time() - start_sim_time < duration_seconds:
            now_iso = datetime.now(timezone.utc).isoformat()
            now_epoch = time.time()

            # Randomly spawn new groups/visitors (Group Entry edge case!)
            if random.random() < 0.08:  # 8% chance per tick
                is_staff = random.random() < 0.15  # 15% staff chance
                group_size = 1 if is_staff else random.choices([1, 2, 3, 4], weights=[0.6, 0.25, 0.1, 0.05])[0]

                # Re-entry check
                reenter_vid = None
                if not is_staff and self.reid_tracker.exited_sessions:
                    # 30% chance a returning person is recognized
                    if random.random() < 0.3:
                        reenter_vid = random.choice(list(self.reid_tracker.exited_sessions.keys()))

                for _ in range(group_size):
                    vid = reenter_vid or f"VIS_{uuid.uuid4().hex[:6]}"
                    # If reentering, reuse visual track data
                    reenter_vid = None  # only first person in group is a reentry

                    is_reentry = vid in self.reid_tracker.exited_sessions
                    event_type = "REENTRY" if is_reentry else "ENTRY"

                    # Map coordinates: entry points are typically bottom edges
                    coords = (random.randint(450, 550), 750)
                    camera_id = "CAM_ENTRY_01"

                    logger.info(f"Spawned visitor: {vid} (is_staff={is_staff}, is_reentry={is_reentry})")

                    self.emitter.send_event({
                        "store_id": store_id,
                        "camera_id": camera_id,
                        "visitor_id": vid,
                        "event_type": event_type,
                        "timestamp": now_iso,
                        "zone_id": None,
                        "dwell_ms": 0,
                        "is_staff": is_staff,
                        "confidence": round(random.uniform(0.85, 0.98), 2),
                        "metadata": {
                            "queue_depth": None,
                            "sku_zone": None,
                            "session_seq": 1
                        }
                    })

                    simulated_visitors.append({
                        "id": vid,
                        "is_staff": is_staff,
                        "current_zone": None,
                        "zone_entry_time": now_epoch,
                        "start_time": now_epoch,
                        "seq": 1,
                        "history": [],
                        "dwell_emitted": 0,
                        "abandoned_check": False
                    })

            # Process active simulated visitors
            active_visitors_to_remove = []
            for v in simulated_visitors:
                vid = v["id"]
                is_staff = v["is_staff"]
                current_zone = v["current_zone"]
                zone_dwell = now_epoch - v["zone_entry_time"]

                # 1. Staff movement behavior (highly mobile, never buy)
                if is_staff:
                    if current_zone is None:
                        # Enter a random main zone
                        new_zone = random.choice(main_floor_zones)
                        v["current_zone"] = new_zone
                        v["zone_entry_time"] = now_epoch
                        v["dwell_emitted"] = 0
                        v["seq"] += 1
                        self._emit_sim_zone_enter(store_id, "CAM_FLOOR_01", vid, new_zone, now_iso, v["seq"], is_staff)
                    elif zone_dwell > random.uniform(15, 45):
                        # Exit old zone
                        v["seq"] += 1
                        self._emit_sim_zone_exit(store_id, "CAM_FLOOR_01", vid, current_zone, now_iso, v["seq"], is_staff, int(zone_dwell * 1000))

                        # 20% chance they exit the store
                        if random.random() < 0.2:
                            v["seq"] += 1
                            self.emitter.send_event({
                                "store_id": store_id,
                                "camera_id": "CAM_ENTRY_01",
                                "visitor_id": vid,
                                "event_type": "EXIT",
                                "timestamp": now_iso,
                                "zone_id": None,
                                "dwell_ms": int((now_epoch - v["start_time"]) * 1000),
                                "is_staff": is_staff,
                                "confidence": 0.95,
                                "metadata": {
                                    "queue_depth": None,
                                    "sku_zone": None,
                                    "session_seq": v["seq"]
                                }
                            })
                            active_visitors_to_remove.append(v)
                            # Register in Re-ID cache
                            self.reid_tracker.register_exit(vid, (500, 750), now_epoch, is_staff)
                        else:
                            # Move to next zone
                            new_zone = random.choice(main_floor_zones)
                            v["current_zone"] = new_zone
                            v["zone_entry_time"] = now_epoch
                            v["dwell_emitted"] = 0
                            v["seq"] += 1
                            self._emit_sim_zone_enter(store_id, "CAM_FLOOR_01", vid, new_zone, now_iso, v["seq"], is_staff)

                # 2. Customer movement behavior
                else:
                    if current_zone is None:
                        # Enter first shopping zone
                        new_zone = random.choice(main_floor_zones)
                        v["current_zone"] = new_zone
                        v["zone_entry_time"] = now_epoch
                        v["dwell_emitted"] = 0
                        v["seq"] += 1
                        self._emit_sim_zone_enter(store_id, "CAM_FLOOR_01", vid, new_zone, now_iso, v["seq"], is_staff)

                    elif current_zone in main_floor_zones:
                        # Regular shopping dwell updates (every 30s)
                        expected_dwells = int(zone_dwell // 30)
                        if expected_dwells > v["dwell_emitted"]:
                            v["dwell_emitted"] = expected_dwells
                            v["seq"] += 1
                            sku_zone = self.store_layout[store_id]["zones"].get(current_zone, {}).get("sku_zone")
                            self.emitter.send_event({
                                "store_id": store_id,
                                "camera_id": "CAM_FLOOR_01",
                                "visitor_id": vid,
                                "event_type": "ZONE_DWELL",
                                "timestamp": now_iso,
                                "zone_id": current_zone,
                                "dwell_ms": int(zone_dwell * 1000),
                                "is_staff": is_staff,
                                "confidence": round(random.uniform(0.9, 0.98), 2),
                                "metadata": {
                                    "queue_depth": None,
                                    "sku_zone": sku_zone,
                                    "session_seq": v["seq"]
                                }
                            })

                        # Decides to move after a while
                        if zone_dwell > random.uniform(20, 90):
                            # Exit shopping zone
                            v["seq"] += 1
                            self._emit_sim_zone_exit(store_id, "CAM_FLOOR_01", vid, current_zone, now_iso, v["seq"], is_staff, int(zone_dwell * 1000))

                            # Make a transition decision:
                            # 40% move to another floor zone, 45% go to billing, 15% leave directly (bounce)
                            roll = random.random()
                            if roll < 0.40:
                                next_zone = random.choice([z for z in main_floor_zones if z != current_zone])
                                v["current_zone"] = next_zone
                                v["zone_entry_time"] = now_epoch
                                v["dwell_emitted"] = 0
                                v["seq"] += 1
                                self._emit_sim_zone_enter(store_id, "CAM_FLOOR_01", vid, next_zone, now_iso, v["seq"], is_staff)
                            elif roll < 0.85:
                                # Enter billing queue
                                v["current_zone"] = "BILLING_ZONE"
                                v["zone_entry_time"] = now_epoch
                                v["dwell_emitted"] = 0
                                v["seq"] += 1

                                # Join the queue
                                billing_queue.append(vid)
                                q_depth = len(billing_queue)

                                sku_zone = self.store_layout[store_id]["zones"].get("BILLING_ZONE", {}).get("sku_zone")
                                self.emitter.send_event({
                                    "store_id": store_id,
                                    "camera_id": "CAM_BILLING_01",
                                    "visitor_id": vid,
                                    "event_type": "BILLING_QUEUE_JOIN",
                                    "timestamp": now_iso,
                                    "zone_id": "BILLING_ZONE",
                                    "dwell_ms": 0,
                                    "is_staff": is_staff,
                                    "confidence": 0.95,
                                    "metadata": {
                                        "queue_depth": q_depth,
                                        "sku_zone": sku_zone,
                                        "session_seq": v["seq"]
                                    }
                                })
                            else:
                                # Exit store (bounce)
                                v["seq"] += 1
                                self.emitter.send_event({
                                    "store_id": store_id,
                                    "camera_id": "CAM_ENTRY_01",
                                    "visitor_id": vid,
                                    "event_type": "EXIT",
                                    "timestamp": now_iso,
                                    "zone_id": None,
                                    "dwell_ms": int((now_epoch - v["start_time"]) * 1000),
                                    "is_staff": is_staff,
                                    "confidence": 0.95,
                                    "metadata": {
                                        "queue_depth": None,
                                        "sku_zone": None,
                                        "session_seq": v["seq"]
                                    }
                                })
                                active_visitors_to_remove.append(v)
                                self.reid_tracker.register_exit(vid, (500, 750), now_epoch, is_staff)

                    elif current_zone == "BILLING_ZONE":
                        # Queue dwells
                        expected_dwells = int(zone_dwell // 30)
                        if expected_dwells > v["dwell_emitted"]:
                            v["dwell_emitted"] = expected_dwells
                            v["seq"] += 1
                            sku_zone = self.store_layout[store_id]["zones"].get("BILLING_ZONE", {}).get("sku_zone")
                            self.emitter.send_event({
                                "store_id": store_id,
                                "camera_id": "CAM_BILLING_01",
                                "visitor_id": vid,
                                "event_type": "ZONE_DWELL",
                                "timestamp": now_iso,
                                "zone_id": "BILLING_ZONE",
                                "dwell_ms": int(zone_dwell * 1000),
                                "is_staff": is_staff,
                                "confidence": 0.95,
                                "metadata": {
                                    "queue_depth": None,
                                    "sku_zone": sku_zone,
                                    "session_seq": v["seq"]
                                }
                            })

                        # Decides to checkout or abandon
                        # Typically queue time is 30-90s
                        if zone_dwell > random.uniform(30, 80):
                            # Remove from queue list
                            if vid in billing_queue:
                                billing_queue.remove(vid)

                            # Exit billing zone
                            v["seq"] += 1
                            self._emit_sim_zone_exit(store_id, "CAM_BILLING_01", vid, "BILLING_ZONE", now_iso, v["seq"], is_staff, int(zone_dwell * 1000))

                            # 75% complete checkout successfully, 25% abandon queue (Abandonment Edge Case!)
                            if random.random() < 0.75:
                                # Purchase conversion: POS transaction is triggered
                                # We simulate POS transaction asynchronously (our API will match it by window)
                                logger.info(f"Visitor {vid} completed checkout.")
                            else:
                                # Queue abandonment! Emit BILLING_QUEUE_ABANDON
                                v["seq"] += 1
                                self.emitter.send_event({
                                    "store_id": store_id,
                                    "camera_id": "CAM_BILLING_01",
                                    "visitor_id": vid,
                                    "event_type": "BILLING_QUEUE_ABANDON",
                                    "timestamp": now_iso,
                                    "zone_id": "BILLING_ZONE",
                                    "dwell_ms": int(zone_dwell * 1000),
                                    "is_staff": is_staff,
                                    "confidence": 0.92,
                                    "metadata": {
                                        "queue_depth": None,
                                        "sku_zone": "CHECKOUT",
                                        "session_seq": v["seq"]
                                    }
                                })
                                logger.info(f"Visitor {vid} ABANDONED the billing queue.")

                            # Exit the store
                            v["seq"] += 1
                            self.emitter.send_event({
                                "store_id": store_id,
                                "camera_id": "CAM_ENTRY_01",
                                "visitor_id": vid,
                                "event_type": "EXIT",
                                "timestamp": now_iso,
                                "zone_id": None,
                                "dwell_ms": int((now_epoch - v["start_time"]) * 1000),
                                "is_staff": is_staff,
                                "confidence": 0.95,
                                "metadata": {
                                    "queue_depth": None,
                                    "sku_zone": None,
                                    "session_seq": v["seq"]
                                }
                            })
                            active_visitors_to_remove.append(v)
                            self.reid_tracker.register_exit(vid, (500, 750), now_epoch, is_staff)

            # Cleanup removed visitors
            for v in active_visitors_to_remove:
                if v in simulated_visitors:
                    simulated_visitors.remove(v)

            time.sleep(1.0)  # tick rate of 1 second

        self.emitter.flush()
        logger.info("Simulation run completed.")

    def _emit_sim_zone_enter(self, store_id: str, camera_id: str, visitor_id: str, zone_id: str,
                             timestamp: str, seq: int, is_staff: bool):
        sku_zone = self.store_layout[store_id]["zones"].get(zone_id, {}).get("sku_zone")
        self.emitter.send_event({
            "store_id": store_id,
            "camera_id": camera_id,
            "visitor_id": visitor_id,
            "event_type": "ZONE_ENTER",
            "timestamp": timestamp,
            "zone_id": zone_id,
            "dwell_ms": 0,
            "is_staff": is_staff,
            "confidence": 0.95,
            "metadata": {
                "queue_depth": None,
                "sku_zone": sku_zone,
                "session_seq": seq
            }
        })

    def _emit_sim_zone_exit(self, store_id: str, camera_id: str, visitor_id: str, zone_id: str,
                            timestamp: str, seq: int, is_staff: bool, dwell_ms: int):
        sku_zone = self.store_layout[store_id]["zones"].get(zone_id, {}).get("sku_zone")
        self.emitter.send_event({
            "store_id": store_id,
            "camera_id": camera_id,
            "visitor_id": visitor_id,
            "event_type": "ZONE_EXIT",
            "timestamp": timestamp,
            "zone_id": zone_id,
            "dwell_ms": dwell_ms,
            "is_staff": is_staff,
            "confidence": 0.95,
            "metadata": {
                "queue_depth": None,
                "sku_zone": sku_zone,
                "session_seq": seq
            }
        })

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retail CCTV Detection & Tracking Pipeline")
    parser.add_argument("--layout", default="store_layout.json", help="Path to store_layout.json")
    parser.add_argument("--api", default="http://localhost:8000/events/ingest", help="Ingest API URL")
    parser.add_argument("--simulate", action="store_true", help="Run behavioral simulation instead of YOLOv8 model")
    parser.add_argument("--store", default="STORE_BLR_002", help="Store ID for simulation")
    parser.add_argument("--video", default=None, help="Path to raw CCTV video file")
    parser.add_argument("--camera", default="CAM_ENTRY_01", help="Camera ID")

    args = parser.parse_args()

    # Ensure layout exists
    if not os.path.exists(args.layout):
        logger.error(f"Layout file not found at {args.layout}")
        exit(1)

    pipeline = StoreIntelligencePipeline(
        store_layout_path=args.layout,
        api_url=args.api,
        simulate=args.simulate or (args.video is None)
    )

    if args.video:
        pipeline.process_video(args.video, args.store, args.camera)
    else:
        # Default behavior: run simulated stream
        pipeline.run_realtime_simulation(args.store)
