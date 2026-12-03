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
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                time.sleep(POLL_SECONDS)
                continue

            # Start at the current end so old file rows are not resent.
            f.seek(0, os.SEEK_END)
            position = f.tell()
            print("Watching new rows in", CSV_PATH)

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
                if len(values) != len(reader.fieldnames):
                    continue

                raw = {
                    k.strip(): v
                    for k, v in zip(reader.fieldnames, values)
                }
                features = {}
                for model_name, capture_name in mapping.items():
                    target_name = api_feature_lookup.get(norm_name(model_name))
                    if target_name and capture_name in raw:
                        features[target_name] = as_number(raw[capture_name])

                if features:
                    buffer.append(features)

                if len(buffer) >= BATCH_SIZE:
                    send(buffer)
                    buffer.clear()

    except KeyboardInterrupt:
        send(buffer)
        print("Stopped.")
        sys.exit(0)
    except Exception as e:
        print("Collector will retry:", e)
        time.sleep(2)