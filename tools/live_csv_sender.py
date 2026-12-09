import csv
import json
import os
import sys
import time

import requests

CSV_PATH = os.environ.get("FLOW_CSV", r"C:\nids\live\flows.csv")
API = os.environ.get("NIDS_API", "http://127.0.0.1:8001")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "25"))
MAX_BATCH_WAIT = float(os.environ.get("MAX_BATCH_WAIT", "1.0"))
POLL_SECONDS = 0.25
START_AT_END = os.environ.get("FLOW_CSV_START_AT_END", "1") == "1"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "backend"))
from live_features import load_capture_mapping, map_capture_features

api_features = requests.get(f"{API}/features", timeout=10).json()["feature_names"]
mapping = load_capture_mapping(os.path.join(PROJECT_ROOT, "backend", "IDS_Project"))
buffer = []
buffer_started = None


def as_number(value):
    try:
        value = float(value)
        return value if value == value and abs(value) != float("inf") else None
    except (TypeError, ValueError):
        return None


def send(rows):
    if not rows:
        return

    response = requests.post(
        f"{API}/predict/batch?store=true",
        json={"flows": [{"features": row} for row in rows]},
        timeout=30,
    )
    response.raise_for_status()
    body = response.json()
    print(body, flush=True)


while True:
    if not os.path.exists(CSV_PATH):
        time.sleep(POLL_SECONDS)
        continue

    try:
        with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
            header_line = f.readline()
            if not header_line:
                time.sleep(POLL_SECONDS)
                continue

            fieldnames = next(csv.reader([header_line]))
            if not fieldnames:
                time.sleep(POLL_SECONDS)
                continue

            # Live mode starts at the current end; set FLOW_CSV_START_AT_END=0 for explicit replay.
            if START_AT_END:
                f.seek(0, os.SEEK_END)
            position = f.tell()
            print("Watching new rows in" if START_AT_END else "Reading existing and new rows in", CSV_PATH)

            while True:
                f.seek(position)
                line = f.readline()
                if not line:
                    if buffer and buffer_started is not None and time.monotonic() - buffer_started >= MAX_BATCH_WAIT:
                        send(buffer)
                        buffer.clear()
                        buffer_started = None
                    time.sleep(POLL_SECONDS)
                    continue

                # Wait for the capture app to finish writing this CSV row.
                if not line.endswith(("\n", "\r")):
                    time.sleep(POLL_SECONDS)
                    continue

                position = f.tell()
                values = next(csv.reader([line]))
                if len(values) != len(fieldnames):
                    continue

                raw = {k.strip(): v for k, v in zip(fieldnames, values)}
                features = map_capture_features(raw, api_features, mapping)

                if features:
                    if not buffer:
                        buffer_started = time.monotonic()
                    buffer.append(features)
                    if len(buffer) % 5 == 0:
                        print(f"Buffered {len(buffer)}/{BATCH_SIZE} flows", flush=True)

                if len(buffer) >= BATCH_SIZE or (
                    buffer and buffer_started is not None
                    and time.monotonic() - buffer_started >= MAX_BATCH_WAIT
                ):
                    print(f"Sending batch of {len(buffer)} flows to the model...", flush=True)
                    send(buffer)
                    buffer.clear()
                    buffer_started = None

    except KeyboardInterrupt:
        send(buffer)
        print("Stopped.")
        sys.exit(0)
    except Exception as e:
        print("Collector will retry:", e)
        time.sleep(2)