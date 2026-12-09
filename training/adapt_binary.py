"""Reviewed, gated binary-model adaptation for flat or deployed NIDS bundles.

This tool does not learn labels from unreviewed traffic. It creates a candidate bundle;
the running API is unchanged until the candidate is explicitly selected as MODEL_DIR.
"""
import argparse
import json
import os
import shutil
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sqlalchemy import create_engine, text
from xgboost import XGBClassifier


def first_existing(*paths):
    for path in paths:
        if path and os.path.isfile(path):
            return path
    raise FileNotFoundError("Required file not found: " + " | ".join(p for p in paths if p))


def labels_and_binary(frame):
    labels = frame["Label"].astype(str).str.strip().str.lower()
    y = (~labels.isin({"normal", "benign"})).astype(int).to_numpy()
    return labels, y


def load_xy(frame, features, imputer):
    X = frame.reindex(columns=features).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = imputer.transform(X)
    labels, y = labels_and_binary(frame)
    return X, labels, y


def hybrid_predict(rf, xgb_model, X):
    return ((rf.predict(X).astype(int) == 1) |
            (xgb_model.predict(X).astype(int) == 1)).astype(int)


def log_event(database_url, old_version, candidate_version, decision, metrics):
    if not database_url:
        return
    try:
        engine = create_engine(database_url, pool_pre_ping=True)
        with engine.begin() as c:
            c.execute(text(
                "INSERT INTO adaptation_events "
                "(old_version, candidate_version, decision, metrics) "
                "VALUES (:o, :n, :d, :m)"
            ), {"o": old_version, "n": candidate_version, "d": decision,
                "m": json.dumps(metrics, allow_nan=False)})
        engine.dispose()
    except Exception as exc:
        print("Could not write adaptation history to MySQL:", exc)


parser = argparse.ArgumentParser(
    description="Train an analyst-reviewed candidate and reject it if old detections degrade."
)
parser.add_argument("--model-dir", required=True)
parser.add_argument("--reviewed", required=True, help="Training rows reviewed and labeled by an analyst.")
parser.add_argument("--reviewed-val", required=True, help="Separate reviewed attack plus normal validation rows.")
parser.add_argument("--out", required=True)
parser.add_argument("--replay", default=None, help="Override replay_train.csv.gz when not packaged with the bundle.")
parser.add_argument("--old-validation", default=None, help="Override old_validation.csv.gz when not packaged with the bundle.")
parser.add_argument("--database-url", default=os.getenv("DATABASE_URL"))
args = parser.parse_args()

model_dir = os.path.abspath(args.model_dir)
out_dir = os.path.abspath(args.out)
if os.path.exists(out_dir):
    raise FileExistsError(f"Output already exists: {out_dir}")

nested = os.path.isfile(os.path.join(model_dir, "models", "random_forest.joblib"))
if nested:
    features_path = first_existing(os.path.join(model_dir, "configuration", "feature_names.json"))
    imputer_path = first_existing(os.path.join(model_dir, "preprocessing", "imputer.joblib"))
    rf_path = first_existing(os.path.join(model_dir, "models", "random_forest.joblib"))
    xgb_path = first_existing(os.path.join(model_dir, "models", "xgboost.json"))
    metadata_path = first_existing(os.path.join(model_dir, "configuration", "model_metadata.json"))
else:
    features_path = first_existing(os.path.join(model_dir, "features.json"))
    imputer_path = first_existing(os.path.join(model_dir, "imputer.joblib"))
    rf_path = first_existing(os.path.join(model_dir, "rf.joblib"))
    xgb_path = first_existing(os.path.join(model_dir, "xgb.joblib"))
    metadata_path = first_existing(os.path.join(model_dir, "metadata.json"))

features = json.load(open(features_path, encoding="utf-8"))
imputer = joblib.load(imputer_path)
old_rf = joblib.load(rf_path)
if nested:
    old_xgb = XGBClassifier()
    old_xgb.load_model(xgb_path)
else:
    old_xgb = joblib.load(xgb_path)

replay_path = first_existing(args.replay, os.path.join(model_dir, "replay_train.csv.gz"))
old_val_path = first_existing(args.old_validation, os.path.join(model_dir, "old_validation.csv.gz"))
replay = pd.read_csv(replay_path, low_memory=False)
reviewed = pd.read_csv(args.reviewed, low_memory=False)
reviewed_val = pd.read_csv(args.reviewed_val, low_memory=False)
old_val = pd.read_csv(old_val_path, low_memory=False)

for name, frame in [("replay", replay), ("reviewed", reviewed),
                    ("reviewed_val", reviewed_val), ("old_validation", old_val)]:
    if "Label" not in frame:
        raise ValueError(f"{name} data must include a Label column.")

labels_new_val, y_new_val = labels_and_binary(reviewed_val)
if not (y_new_val == 1).any() or not (y_new_val == 0).any():
    raise ValueError("reviewed-val must contain both reviewed attack and normal rows.")
labels_old, y_old = labels_and_binary(old_val)
if not (y_old == 0).any() or not (y_old == 1).any():
    raise ValueError("old validation must contain normal and known-attack rows.")

replay_parts = [
    group.sample(n=min(len(group), 2_000), random_state=42)
    for _, group in replay.groupby("Label", dropna=False)
]
update_train = pd.concat(replay_parts + [reviewed], ignore_index=True)
X_train, _, y_train = load_xy(update_train, features, imputer)
candidate_rf = clone(old_rf)
candidate_xgb = clone(old_xgb)
candidate_rf.fit(X_train, y_train)
candidate_xgb.fit(X_train, y_train)

X_old, labels_old, y_old = load_xy(old_val, features, imputer)
old_before = hybrid_predict(old_rf, old_xgb, X_old)
old_after = hybrid_predict(candidate_rf, candidate_xgb, X_old)
X_new, _, y_new = load_xy(reviewed_val, features, imputer)
new_after = hybrid_predict(candidate_rf, candidate_xgb, X_new)

old_f1_before = float(f1_score(y_old, old_before, average="macro", zero_division=0))
old_f1_after = float(f1_score(y_old, old_after, average="macro", zero_division=0))
new_attack_recall = float((new_after[y_new == 1] == 1).mean())
new_normal_fpr = float((new_after[y_new == 0] == 1).mean())

class_retention = {}
old_label_values = labels_old.to_numpy()
for label in sorted(set(old_label_values) - {"normal", "benign"}):
    mask = old_label_values == label
    before = float((old_before[mask] == 1).mean())
    after = float((old_after[mask] == 1).mean())
    class_retention[label] = {
        "before_detection_recall": before,
        "after_detection_recall": after,
        "change": after - before,
    }

retention_ok = all(
    item["after_detection_recall"] >= item["before_detection_recall"] - 0.02
    for item in class_retention.values()
)
passed = (
    old_f1_after >= old_f1_before - 0.02
    and retention_ok
    and new_attack_recall >= 0.90
    and new_normal_fpr <= 0.02
)

old_meta = json.load(open(metadata_path, encoding="utf-8"))
old_version = str(old_meta.get("model_version", "unknown"))
candidate_version = old_version + "_candidate_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
decision = "approved" if passed else "rejected"
metrics = {
    "old_macro_f1_before": old_f1_before,
    "old_macro_f1_after": old_f1_after,
    "known_class_detection_recall": class_retention,
    "new_attack_recall": new_attack_recall,
    "new_normal_false_positive_rate": new_normal_fpr,
    "gate_passed": bool(passed),
}
report = {
    "old_version": old_version,
    "candidate_version": candidate_version,
    "decision": decision,
    "metrics": metrics,
    "note": "This updates the binary attack detector; it does not add attack-family classes."
}

os.makedirs(out_dir)
if passed:
    shutil.copytree(model_dir, out_dir, dirs_exist_ok=True)
    if nested:
        joblib.dump(candidate_rf, os.path.join(out_dir, "models", "random_forest.joblib"))
        candidate_xgb.save_model(os.path.join(out_dir, "models", "xgboost.json"))
        out_meta = os.path.join(out_dir, "configuration", "model_metadata.json")
    else:
        joblib.dump(candidate_rf, os.path.join(out_dir, "rf.joblib"))
        joblib.dump(candidate_xgb, os.path.join(out_dir, "xgb.joblib"))
        out_meta = os.path.join(out_dir, "metadata.json")
    meta = json.load(open(out_meta, encoding="utf-8"))
    meta["model_version"] = candidate_version
    meta["adaptation"] = {"method": "analyst-reviewed labels plus balanced replay",
                          "decision": decision, "metrics": metrics}
    json.dump(meta, open(out_meta, "w", encoding="utf-8"), indent=2)

json.dump(report, open(os.path.join(out_dir, "adaptation_report.json"), "w", encoding="utf-8"),
          indent=2, allow_nan=False)
log_event(args.database_url, old_version, candidate_version, decision, metrics)
print(json.dumps(report, indent=2))
print("Adaptation report:", os.path.join(out_dir, "adaptation_report.json"))
if passed:
    print("Candidate bundle:", out_dir)
    print("To deploy, restart the backend with MODEL_DIR set to this candidate directory.")
else:
    raise SystemExit("Candidate rejected; active model was not changed.")
