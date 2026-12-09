import csv
import json
import os
import sys
import time

import requests

CSV_PATH = os.environ.get("FLOW_CSV", r"C:\nids\live\flows.csv")
API = os.environ.get("NIDS_API", "http://127.0.0.1:8001")
BATCH_SIZE = 25
POLL_SECONDS = 0.5

def norm_name(value):
    return "".join(ch.lower() for ch in value if ch.isalnum())

api_features = requests.get(f"{API}/features", timeout=10).json()["feature_names"]
api_feature_lookup = {norm_name(name): name for name in api_features}

# Backend mapping file: model feature name -> CICFlowMeter column name.
MAPPING_PATH = os.environ.get(
    "FEATURE_MAP",
    r"backend\IDS_Project\configuration\feature_mapping_ids2025_to_cse2018.json",
)

mapping = json.load(open(MAPPING_PATH, encoding="utf-8"))
buffer = []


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
    print(response.json())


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

            # The file is positioned just after the header.
            position = f.tell()
            print("Reading existing and new rows in", CSV_PATH)

            while True:
                f.seek(position)
                line = f.readline()
                if not line:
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

                raw = {
                    k.strip(): v
                    for k, v in zip(fieldnames, values)
                }
                raw_lookup = {norm_name(k): k for k in raw}
                features = {}

                for model_name, capture_name in mapping.items():
                    target_name = api_feature_lookup.get(norm_name(model_name))
                    capture_key = norm_name(capture_name)

                    # The mapping calls this CWE; Python CICFlowMeter writes cwr_flag_count.
                    if capture_key == "cweflagcount":
                        capture_key = "cwrflagcount"

                    actual_capture_name = raw_lookup.get(capture_key)
                    if target_name and actual_capture_name:
                        features[target_name] = as_number(raw[actual_capture_name])

                if features:
                    buffer.append(features)
                    if len(buffer) % 5 == 0:
                        print(f"Buffered {len(buffer)}/{BATCH_SIZE} flows", flush=True)

                if len(buffer) >= BATCH_SIZE:
                    print(f"Sending batch of {len(buffer)} flows to the model...", flush=True)
                    send(buffer)
                    buffer.clear()

    except KeyboardInterrupt:
        send(buffer)
        print("Stopped.")
        sys.exit(0)
    except Exception as e:
        print("Collector will retry:", e)
        time.sleep(2)