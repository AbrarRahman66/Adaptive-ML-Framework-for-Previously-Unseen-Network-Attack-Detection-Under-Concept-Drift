import argparse
import json
import os
import shutil

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, recall_score
from sqlalchemy import create_engine
from xgboost import XGBClassifier


def load_xy(path, features, imputer):
    df = pd.read_csv(path, low_memory=False)
    if "Label" not in df:
        raise ValueError(f"{path} needs a Label column")

    X = df.reindex(columns=features).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = imputer.transform(X)

    labels = df["Label"].astype(str).str.strip().str.lower()
    y = (labels != "normal").astype(int).to_numpy()
    return X, y


def hybrid_predict(rf, xgb_model, X):
    return (
        (rf.predict(X).astype(int) == 1)
        | (xgb_model.predict(X).astype(int) == 1)
    ).astype(int)

def load_xy_from_frame(df, features, imputer):
    X = df.reindex(columns=features).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = imputer.transform(X)

    labels = df["Label"].astype(str).str.strip().str.lower()
    y = (labels != "normal").astype(int).to_numpy()
    return X, y

parser = argparse.ArgumentParser()
parser.add_argument("--model-dir", required=True)
parser.add_argument("--reviewed", required=True)
parser.add_argument("--reviewed-val", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()

os.makedirs(args.out, exist_ok=False)

features = json.load(open(
    os.path.join(args.model_dir, "features.json"), encoding="utf-8"
))
imputer = joblib.load(os.path.join(args.model_dir, "imputer.joblib"))
old_rf = joblib.load(os.path.join(args.model_dir, "rf.joblib"))
old_xgb = joblib.load(os.path.join(args.model_dir, "xgb.joblib"))

replay = pd.read_csv(
    os.path.join(args.model_dir, "replay_train.csv.gz"),
    low_memory=False,
)
reviewed = pd.read_csv(args.reviewed, low_memory=False)
reviewed_val = pd.read_csv(args.reviewed_val, low_memory=False)
old_val = pd.read_csv(
    os.path.join(args.model_dir, "old_validation.csv.gz"),
    low_memory=False,
)

for frame_name, frame in [
    ("replay", replay),
    ("reviewed", reviewed),
    ("reviewed_val", reviewed_val),
    ("old_val", old_val),
]:
    if "Label" not in frame:
        raise ValueError(f"{frame_name} data must contain Label")

# Retain a capped sample of both original classes.
replay_parts = []
for _, group in replay.groupby("Label"):
    replay_parts.append(
        group.sample(
            n=min(len(group), 2_000),
            random_state=42,
        )
    )

update_train = pd.concat(
    replay_parts + [reviewed],
    ignore_index=True,
)

X_train, y_train = load_xy_from_frame(update_train, features, imputer)
candidate_rf = clone(old_rf)
candidate_xgb = clone(old_xgb)

candidate_rf.fit(X_train, y_train)
candidate_xgb.fit(X_train, y_train)

X_old, y_old = load_xy(
    os.path.join(args.model_dir, "old_validation.csv.gz"),
    features,
    imputer,
)
X_new_val, y_new_val = load_xy(args.reviewed_val, features, imputer)

old_before = hybrid_predict(old_rf, old_xgb, X_old)
old_after = hybrid_predict(candidate_rf, candidate_xgb, X_old)
new_after = hybrid_predict(candidate_rf, candidate_xgb, X_new_val)

old_f1_before = f1_score(y_old, old_before, average="macro", zero_division=0)
old_f1_after = f1_score(y_old, old_after, average="macro", zero_division=0)

new_attack_recall = recall_score(
    y_new_val, new_after, pos_label=1, zero_division=0
)
normal_mask = y_new_val == 0
new_normal_fpr = (
    float((new_after[normal_mask] == 1).mean())
    if normal_mask.any()
    else 0.0
)

passed = (
    old_f1_after >= old_f1_before - 0.02
    and new_attack_recall >= 0.90
    and new_normal_fpr <= 0.02
)

print("Old macro-F1 before:", round(old_f1_before, 4))
print("Old macro-F1 after: ", round(old_f1_after, 4))
print("New attack recall:  ", round(new_attack_recall, 4))
print("New normal FPR:     ", round(new_normal_fpr, 4))
print("Promotion gate:     ", "PASS" if passed else "FAIL")

if not passed:
    raise SystemExit("Candidate rejected. Active model was not changed.")

# Copy the complete old bundle so preprocessing and AE threshold stay fixed.
shutil.copytree(args.model_dir, args.out, dirs_exist_ok=True)

# Save the changed models as a new versioned candidate bundle.
joblib.dump(candidate_rf, os.path.join(args.out, "rf.joblib"))
joblib.dump(candidate_xgb, os.path.join(args.out, "xgb.joblib"))

meta_path = os.path.join(args.out, "metadata.json")
meta = json.load(open(meta_path, encoding="utf-8"))
meta["model_version"] = meta["model_version"] + "_adapted"
meta["adaptation"] = {
    "method": "reviewed labels plus balanced replay",
    "promoted_gate_passed": True,
}
json.dump(meta, open(meta_path, "w"), indent=2)

print("Candidate bundle saved at:", args.out)
print("To deploy it, stop the backend and restart with MODEL_DIR set to this folder.")