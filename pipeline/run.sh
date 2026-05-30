#!/bin/bash
# Run the pipeline simulation
echo "Starting Retail CCTV Intelligence Pipeline..."
python pipeline/detect.py --simulate --store STORE_BLR_002 --api http://localhost:8000/events/ingest
