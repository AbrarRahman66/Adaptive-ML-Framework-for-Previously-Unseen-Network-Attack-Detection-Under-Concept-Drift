"""Normalize live CICFlowMeter features to the training bundle's feature names and units."""
import json
import math
import os
from pathlib import Path

def norm_name(value):
    return "".join(ch.lower() for ch in str(value) if ch.isalnum())

TIME_FEATURES = {
    "flowduration",
    "flowiatmean", "flowiatstd", "flowiatmax", "flowiatmin",
    "fwdiattotal", "fwdiatmean", "fwdiatstd", "fwdiatmax", "fwdiatmin",
    "bwdiattotal", "bwdiatmean", "bwdiatstd", "bwdiatmax", "bwdiatmin",
    "activemean", "activestd", "activemax", "activemin",
    "idlemean", "idlestd", "idlemax", "idlemin",
}

def load_capture_mapping(model_dir):
    configured = os.environ.get("FEATURE_MAP")
    candidates = [Path(configured)] if configured else []
    candidates.extend([
        Path(model_dir) / "configuration" / "feature_mapping_ids2025_to_cse2018.json",
        Path(__file__).resolve().parent / "IDS_Project" / "configuration" / "feature_mapping_ids2025_to_cse2018.json",
    ])
    for candidate in candidates:
        if candidate and candidate.is_file():
            with candidate.open(encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError("Could not find feature_mapping_ids2025_to_cse2018.json; set FEATURE_MAP.")

def map_capture_features(raw, feature_names, mapping):
    """Map Python CICFlowMeter fields to model fields; its time deltas are seconds,
    while the CICFlowMeter training features are microseconds."""
    raw_lookup = {norm_name(k): k for k in raw}
    feature_lookup = {norm_name(k): k for k in feature_names}
    seconds_to_us = os.environ.get("CICFLOW_TIME_UNIT", "seconds").lower() == "seconds"
    out = {}
    for model_name, capture_name in mapping.items():
        target = feature_lookup.get(norm_name(model_name))
        source_key = norm_name(capture_name)
        # This CICFlowMeter Python release labels a copied forward-URG value as CWR;
        # it is not the training feature, so let the fitted imputer handle it.
        if source_key == "cweflagcount":
            continue
        source = raw_lookup.get(source_key)
        if not target or not source:
            continue
        try:
            value = float(raw[source])
        except (TypeError, ValueError):
            value = None
        if value is not None and (math.isnan(value) or math.isinf(value)):
            value = None
        if value is not None and seconds_to_us and norm_name(model_name) in TIME_FEATURES:
            value *= 1_000_000.0
        out[target] = value
    return out
