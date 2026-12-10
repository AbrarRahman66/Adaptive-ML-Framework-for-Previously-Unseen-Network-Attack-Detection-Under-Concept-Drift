"""Train and package the live multiclass open-set model from IDS2025.

Known attacks are learned as named classes; --exclude is withheld for the
unknown-attack evaluation. The binary production bundle is never overwritten.
"""
import argparse
import json
import os
import re
import shutil
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow import keras
from xgboost import XGBClassifier

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(ROOT, "IDS2025.csv"))
ap.add_argument("--out", default=os.path.join(ROOT, "backend", "IDS_Project", "model_versions", "multiclass_v3"))
ap.add_argument("--exclude", default="DoS/DDoS")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--rf-trees", type=int, default=350)
ap.add_argument("--xgb-trees", type=int, default=350)
ap.add_argument("--ae-epochs", type=int, default=40)
args = ap.parse_args()
np.random.seed(args.seed)

OLD = os.path.join(ROOT, "backend", "IDS_Project", "model_versions", "multiclass_v1")
with open(os.path.join(OLD, "metadata.json"), encoding="utf-8") as f:
    old_meta = json.load(f)
FEATURES = old_meta["features"]  # normalized names shared with CICFlowMeter mapping


def norm_name(v):
    return "".join(ch.lower() for ch in str(v) if ch.isalnum())


def norm_label(v):
    if pd.isna(v): return np.nan
    s = str(v).strip().lower().replace("_", " ").replace("-", " ")
    if s in {"normal", "benign"}: return "Normal"
    if "bot" in s: return "Botnet"
    if "brute" in s or "patator" in s: return "Brute Force"
    if "ddos" in s or s == "dos" or s.startswith("dos "): return "DoS/DDoS"
    if "port scan" in s or "portscan" in s: return "PortScan"
    if "web attack" in s or "xss" in s or "sql injection" in s: return "Web Attack"
    if "infiltration" in s: return "Infiltration"
    if "heartbleed" in s: return "Heartbleed"
    return s.title()


def matrix(frame):
    lookup = {norm_name(c): c for c in frame.columns}
    missing = [f for f in FEATURES if f not in lookup]
    if missing:
        raise SystemExit("IDS2025 is missing selected model features: " + ", ".join(missing))
    X = frame[[lookup[f] for f in FEATURES]].copy()
    X.columns = FEATURES
    X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return X


if not os.path.isfile(args.data):
    raise SystemExit("Dataset not found: " + args.data)
print("Loading", args.data, flush=True)
df = pd.read_csv(args.data, low_memory=False, encoding_errors="replace")
df.columns = [str(c).strip() for c in df.columns]
target = next((c for c in df.columns if norm_name(c) in {"newlabel", "label"}), None)
if not target:
    raise SystemExit("Could not locate Label/newLabel target column.")
df["Label"] = df[target].map(norm_label)
X = matrix(df)
valid = df["Label"].notna() & X.notna().any(axis=1)
pool = X.loc[valid].copy()
pool["Label"] = df.loc[valid, "Label"].to_numpy()
before_dedup = len(pool)
label_variants = pool.groupby(FEATURES, dropna=False, sort=False)["Label"].transform("nunique")
conflicting = int((label_variants > 1).sum())
pool = pool[label_variants == 1].drop_duplicates(subset=FEATURES + ["Label"], keep="first")
df = pool[["Label"]].reset_index(drop=True)
X = pool[FEATURES].reset_index(drop=True)
print(f"Removed {before_dedup - len(pool):,} repeated/conflicting feature rows before splitting "
      f"({conflicting:,} belonged to identical feature vectors with conflicting labels).", flush=True)
exclude = norm_label(args.exclude)
unknown_mask = df["Label"].eq(exclude)
known = df.loc[~unknown_mask].reset_index(drop=True)
X_known = X.loc[~unknown_mask].reset_index(drop=True)
X_unknown = X.loc[unknown_mask].reset_index(drop=True)
if unknown_mask.sum() == 0:
    raise SystemExit(f"Excluded class {exclude!r} has no rows; check the label mapping.")
counts = known["Label"].value_counts()
too_small = counts[counts < 3]
if not too_small.empty:
    raise SystemExit("Need at least 3 rows per known class for train/validation/test splits: " + str(too_small.to_dict()))
X_train, X_rest, y_train, y_rest = train_test_split(
    X_known, known["Label"], test_size=0.30, stratify=known["Label"], random_state=args.seed)
X_val, X_test, y_val, y_test = train_test_split(
    X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=args.seed)
print(f"Rows: train={len(X_train):,}, validation={len(X_val):,}, known test={len(X_test):,}, held-out {exclude}={len(X_unknown):,}", flush=True)

prep = ColumnTransformer([("numeric", SimpleImputer(strategy="median"), FEATURES)], remainder="drop")
rf = Pipeline([("preprocess", prep), ("model", RandomForestClassifier(
    n_estimators=args.rf_trees, class_weight="balanced_subsample", min_samples_leaf=2,
    n_jobs=-1, random_state=args.seed))])
rf.fit(X_train, y_train)
rf_probs = rf.predict_proba(X_val)
rf_labels = rf.named_steps["model"].classes_

encoder = LabelEncoder().fit(y_train)
xgb_prep = ColumnTransformer([("numeric", SimpleImputer(strategy="median"), FEATURES)], remainder="drop")
xgb_pipe = Pipeline([("preprocess", xgb_prep), ("model", XGBClassifier(
    objective="multi:softprob", num_class=len(encoder.classes_), n_estimators=args.xgb_trees,
    max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
    eval_metric="mlogloss", tree_method="hist", n_jobs=-1, random_state=args.seed))])
xgb_pipe.fit(X_train, encoder.transform(y_train))
xgb_probs = xgb_pipe.predict_proba(X_val)
xgb_labels = encoder.classes_

def aligned(probs, labels, class_order):
    lookup = {str(c): i for i, c in enumerate(labels)}
    return np.column_stack([probs[:, lookup[str(c)]] for c in class_order])

classes = sorted(set(map(str, rf_labels)) & set(map(str, xgb_labels)))
rf_val = aligned(rf_probs, rf_labels, classes)
xgb_val = aligned(xgb_probs, xgb_labels, classes)
val_probs = (rf_val + xgb_val) / 2
unknown_threshold = float(np.quantile(val_probs.max(axis=1), 0.05))

# Train a benign-only reconstruction model and calibrate its cutoff on held-out normal rows.
rf_imputer = rf.named_steps["preprocess"].named_transformers_["numeric"]
Xtr_imp = rf_imputer.transform(X_train[FEATURES])
Xva_imp = rf_imputer.transform(X_val[FEATURES])
normal_train = y_train.to_numpy() == "Normal"
normal_val = y_val.to_numpy() == "Normal"
if normal_train.sum() < 20 or normal_val.sum() < 5:
    raise SystemExit("Not enough Normal rows for the benign-only autoencoder calibration.")
scaler = StandardScaler().fit(Xtr_imp[normal_train])
z_train = np.clip(scaler.transform(Xtr_imp[normal_train]), -10, 10).astype("float32")
z_val = np.clip(scaler.transform(Xva_imp[normal_val]), -10, 10).astype("float32")
n_features = len(FEATURES)
ae = keras.Sequential([
    keras.layers.Input(shape=(n_features,)),
    keras.layers.Dense(64, activation="relu"), keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(16, activation="relu"), keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(64, activation="relu"), keras.layers.Dense(n_features),
])
ae.compile(optimizer="adam", loss="mse")
ae.fit(z_train, z_train, validation_data=(z_val, z_val), epochs=args.ae_epochs,
       batch_size=256, verbose=2,
       callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
normal_val_err = np.mean((z_val - ae.predict(z_val, batch_size=2048, verbose=0)) ** 2, axis=1)
ae_threshold = float(np.quantile(normal_val_err, 0.99))

def scores(frame):
    r = rf.predict_proba(frame[FEATURES]); rlabels = rf.named_steps["model"].classes_
    xmat = xgb_pipe.named_steps["preprocess"].transform(frame[FEATURES])
    xp = xgb_pipe.named_steps["model"].predict_proba(xmat)
    xlabels = encoder.classes_
    return (aligned(r, rlabels, classes) + aligned(xp, xlabels, classes)) / 2

def anomaly_errors(frame):
    values = rf_imputer.transform(frame[FEATURES])
    z = np.clip(scaler.transform(values), -10, 10).astype("float32")
    return np.mean((z - ae.predict(z, batch_size=2048, verbose=0)) ** 2, axis=1)

test_probs = scores(X_test)
test_pred = np.asarray(classes, dtype=object)[test_probs.argmax(axis=1)]
test_conf = test_probs.max(axis=1)
test_err = anomaly_errors(X_test)
test_reject = (test_conf < unknown_threshold) | (test_err > ae_threshold)
test_open = np.where(test_reject, "Unknown/Suspicious", test_pred)
unk_probs = scores(X_unknown)
unk_pred = np.asarray(classes, dtype=object)[unk_probs.argmax(axis=1)]
unk_err = anomaly_errors(X_unknown)
unk_reject = (unk_probs.max(axis=1) < unknown_threshold) | (unk_err > ae_threshold)
unk_open = np.where(unk_reject, "Unknown/Suspicious", unk_pred)
print("\nKnown test report (known validation-derived reject threshold):")
print(classification_report(y_test, test_open, labels=classes + ["Unknown/Suspicious"], zero_division=0))
print(f"Known test rows rejected as Unknown/Suspicious: {test_reject.mean():.2%}")
print(f"Held-out {exclude} rejected as Unknown/Suspicious: {unk_reject.mean():.2%}")
print("Known test macro-F1:", round(f1_score(y_test, test_open, labels=classes, average="macro", zero_division=0), 4))

out = os.path.abspath(args.out)
os.makedirs(out, exist_ok=True)
rf_path = os.path.join(out, "rf_pipeline.joblib")
xgb_path = os.path.join(out, "xgb_model.json")
joblib.dump(rf, rf_path, compress=3)
xgb_pipe.named_steps["model"].save_model(xgb_path)
joblib.dump(encoder, os.path.join(out, "xgb_label_encoder.joblib"), compress=3)
ae.save(os.path.join(out, "autoencoder.keras"))
joblib.dump({"feature_names": FEATURES, "medians": rf_imputer.statistics_,
             "scaler": scaler, "threshold": ae_threshold},
            os.path.join(out, "autoencoder_preprocessing.joblib"), compress=3)
known_train = X_train.copy(); known_train["Label"] = y_train.to_numpy()
known_val = X_val.copy(); known_val["Label"] = y_val.to_numpy()
known_train.to_csv(os.path.join(out, "replay_train.csv.gz"), index=False, compression="gzip")
known_val.to_csv(os.path.join(out, "old_validation.csv.gz"), index=False, compression="gzip")
X_unknown.assign(Label=df.loc[unknown_mask, "Label"].to_numpy()).to_csv(
    os.path.join(out, "held_out_unknown.csv.gz"), index=False, compression="gzip")
metrics = {"known_test_macro_f1": float(f1_score(y_test, test_open, labels=classes, average="macro", zero_division=0)),
           "known_test_unknown_rejection_rate": float(test_reject.mean()),
           "held_out_label": exclude, "held_out_unknown_rejection_rate": float(unk_reject.mean()),
           "known_test_rows": int(len(X_test)), "held_out_rows": int(len(X_unknown)),
           "known_classes": classes, "unknown_threshold": unknown_threshold, "autoencoder_threshold": ae_threshold}
with open(os.path.join(out, "evaluation.json"), "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)
version = os.path.basename(out)
metadata = {"model_version": version, "task": "multiclass_open_set", "built": time.strftime("%Y-%m-%d %H:%M:%S"),
           "trained_on": ["IDS2025"], "known_classes": classes, "held_out_classes": [exclude],
           "features": FEATURES, "rf_unknown_threshold": unknown_threshold,
           "xgb_unknown_threshold": unknown_threshold, "unknown_threshold": unknown_threshold,
           "autoencoder_threshold": ae_threshold, "xgb_classes": encoder.classes_.tolist(),
           "versions": {"python": os.sys.version.split()[0], "sklearn": sklearn.__version__,
                        "xgboost": xgboost.__version__, "tensorflow": tf.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__}}
with open(os.path.join(out, "metadata.json"), "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)
print("\nSaved multiclass bundle:", out)
print("Files: rf_pipeline.joblib, xgb_model.json, xgb_label_encoder.joblib, autoencoder.keras, autoencoder_preprocessing.joblib, replay_train.csv.gz, old_validation.csv.gz")
