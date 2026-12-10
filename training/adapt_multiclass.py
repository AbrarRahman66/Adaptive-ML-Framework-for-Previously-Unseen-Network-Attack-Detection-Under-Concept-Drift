"""Train a multiclass candidate from analyst-confirmed family labels and replay.

Simulated labels are deliberately excluded. The candidate is saved to the model
registry with a promotion report; the live model is not changed by this script.
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras
from xgboost import XGBClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", required=True)
ap.add_argument("--db", required=True)
ap.add_argument("--registry", required=True)
ap.add_argument("--version", required=True)
ap.add_argument("--min-per-class", type=int, default=50)
ap.add_argument("--max-old-f1-drop", type=float, default=0.02)
ap.add_argument("--max-normal-fpr-rise", type=float, default=0.01)
ap.add_argument("--min-new-recall", type=float, default=0.80)
ap.add_argument("--replay-per-class", type=int, default=3000)
args = ap.parse_args()

def norm_name(v): return "".join(ch.lower() for ch in str(v) if ch.isalnum())
def norm_class(v):
    s = str(v or "").strip()
    if not s: return ""
    k = s.lower().replace("_", " ").replace("-", " ")
    if k in {"attack", "threat", "unknown", "unknown/suspicious", "suspicious"}: return ""
    if k in {"normal", "benign"}: return "Normal"
    if "ddos" in k or k == "dos" or k.startswith("dos "): return "DoS/DDoS"
    if "brute" in k or "patator" in k: return "Brute Force"
    if "portscan" in k or "port scan" in k: return "PortScan"
    if "web" in k or "xss" in k or "sql injection" in k: return "Web Attack"
    if "bot" in k: return "Botnet"
    if "infiltration" in k: return "Infiltration"
    return s.strip().title()

with open(os.path.join(args.bundle, "metadata.json"), encoding="utf-8") as f:
    meta = json.load(f)
if meta.get("task") != "multiclass_open_set":
    raise SystemExit("Activate a multiclass_open_set model before building this candidate.")
features = meta["features"]
classes = list(meta["known_classes"])
engine = create_engine(args.db, pool_pre_ping=True)
with engine.connect() as c:
    rows = c.execute(text("""SELECT r.label, r.attack_family, r.source, f.features
        FROM review_labels r JOIN flows f ON f.flow_id=r.flow_id
        WHERE r.source='analyst' AND f.features IS NOT NULL""")).mappings().all()
reviewed = []
for r in rows:
    label = "Normal" if r["label"] == "normal" else norm_class(r["attack_family"])
    if not label:
        continue
    f = json.loads(r["features"]) if isinstance(r["features"], str) else r["features"]
    by_norm = {norm_name(k): v for k, v in f.items()}
    reviewed.append({**{name: by_norm.get(name) for name in features}, "Label": label})
R = pd.DataFrame(reviewed)
if R.empty:
    raise SystemExit("No usable analyst-confirmed family labels. Mark attacks with an attack family and normals as Normal.")
R[features] = R[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
counts = R["Label"].value_counts()
new_classes = sorted(c for c in counts.index if c not in classes and c != "Normal" and counts[c] >= args.min_per_class)
if not new_classes:
    raise SystemExit("No new attack-family labels found. This adapter adds new named classes; current known labels are: " + ", ".join(classes))
if counts.get("Normal", 0) < args.min_per_class:
    raise SystemExit(f"Need at least {args.min_per_class} analyst-reviewed Normal flows; found {int(counts.get('Normal', 0))}.")
ignored = {str(c): int(n) for c, n in counts.items() if c not in classes and c not in new_classes and c != "Normal"}
if ignored:
    print("New families below the per-class minimum are excluded from this candidate:", ignored)
R = R[R.Label.isin(set(classes) | set(new_classes) | {"Normal"})].copy()
Rtrain, Rval = train_test_split(R, test_size=0.25, stratify=R.Label, random_state=42)

replay_path = os.path.join(args.bundle, "replay_train.csv.gz")
old_val_path = os.path.join(args.bundle, "old_validation.csv.gz")
if not os.path.isfile(replay_path) or not os.path.isfile(old_val_path):
    raise SystemExit("Active model bundle must include replay_train.csv.gz and old_validation.csv.gz; rebuild/export it from the training notebook first.")
replay = pd.read_csv(replay_path)
old_val = pd.read_csv(old_val_path)
replay["Label"] = replay["Label"].map(norm_class)
old_val["Label"] = old_val["Label"].map(norm_class)
replay[features] = replay[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
old_val[features] = old_val[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
parts = []
for cls, g in replay.groupby("Label"):
    parts.append(g.sample(n=min(len(g), args.replay_per_class), random_state=42))
replay = pd.concat(parts, ignore_index=True)
Xtrain = pd.concat([replay[features], Rtrain[features]], ignore_index=True)
ytrain = pd.concat([replay.Label, Rtrain.Label], ignore_index=True)
weights = np.r_[np.ones(len(replay)), np.full(len(Rtrain), 5.0)]
encoder = LabelEncoder().fit(ytrain)

def make_rf():
    return Pipeline([("preprocess", ColumnTransformer([("numeric", SimpleImputer(strategy="median"), features)], remainder="drop")),
                     ("model", RandomForestClassifier(n_estimators=350, class_weight="balanced_subsample",
                      min_samples_leaf=2, n_jobs=-1, random_state=42))])

rf = make_rf().fit(Xtrain, ytrain, model__sample_weight=weights)
xp = ColumnTransformer([("numeric", SimpleImputer(strategy="median"), features)], remainder="drop")
Ximp = xp.fit_transform(Xtrain)
xgb = XGBClassifier(objective="multi:softprob", num_class=len(encoder.classes_), n_estimators=350,
                     max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                     eval_metric="mlogloss", tree_method="hist", n_jobs=-1, random_state=42)
xgb.fit(Ximp, encoder.transform(ytrain), sample_weight=weights)

def ensemble(frame, rf_model, xgb_model, enc):
    rp = rf_model.predict_proba(frame[features]); rcls = rf_model.named_steps["model"].classes_
    xx = rf_model.named_steps["preprocess"].transform(frame[features])
    xp = xgb_model.predict_proba(xx)
    order = sorted(set(map(str, rcls)) & set(map(str, enc.classes_)))
    ri = {str(v): i for i, v in enumerate(rcls)}
    ei = {str(v): i for i, v in enumerate(enc.classes_)}
    p = np.column_stack([(rp[:, ri[c]] + xp[:, ei[c]]) / 2 for c in order])
    return order, np.asarray(order, dtype=object)[p.argmax(axis=1)], p

ae_prep = joblib.load(os.path.join(args.bundle, "autoencoder_preprocessing.joblib"))
ae = keras.models.load_model(os.path.join(args.bundle, "autoencoder.keras"))
def ae_errors(frame):
    vals = base_rf.named_steps["preprocess"].transform(frame[features])
    z = np.clip(ae_prep["scaler"].transform(vals), -10, 10).astype("float32")
    return np.mean((z - ae.predict(z, batch_size=2048, verbose=0)) ** 2, axis=1)

old_classes = [c for c in classes if c in set(old_val.Label)]
# The baseline class score is computed with the active bundle's own heads.
base_rf = joblib.load(os.path.join(args.bundle, "rf_pipeline.joblib"))
base_xgb = XGBClassifier(); base_xgb.load_model(os.path.join(args.bundle, "xgb_model.json"))
base_enc = joblib.load(os.path.join(args.bundle, "xgb_label_encoder.joblib"))
base_order, old_base_pred, base_probs = ensemble(old_val, base_rf, base_xgb, base_enc)
old_order, old_after_pred, old_probs = ensemble(old_val, rf, xgb, encoder)
_, _, pv = ensemble(pd.concat([old_val[features], Rval[features]], ignore_index=True), rf, xgb, encoder)
threshold = float(np.quantile(pv.max(axis=1), 0.05))
ae_old = ae_errors(old_val)
old_base_pred[(base_probs.max(axis=1) < float(meta["unknown_threshold"])) | (ae_old > float(ae_prep["threshold"]))] = "Unknown/Suspicious"
old_after_pred[(old_probs.max(axis=1) < threshold) | (ae_old > float(ae_prep["threshold"]))] = "Unknown/Suspicious"
old_y = old_val.Label.to_numpy()
f1_before = float(f1_score(old_y, old_base_pred, labels=old_classes, average="macro", zero_division=0))
f1_after = float(f1_score(old_y, old_after_pred, labels=old_classes, average="macro", zero_division=0))
normal_mask = old_y == "Normal"
fpr_before = float(np.mean(old_base_pred[normal_mask] != "Normal")) if normal_mask.any() else 0.0
fpr_after = float(np.mean(old_after_pred[normal_mask] != "Normal")) if normal_mask.any() else 0.0
_, val_pred, val_probs = ensemble(Rval, rf, xgb, encoder)
ae_review = ae_errors(Rval)
val_pred[(val_probs.max(axis=1) < threshold) | (ae_review > float(ae_prep["threshold"]))] = "Unknown/Suspicious"
new_recall = {c: float(recall_score(Rval.Label.to_numpy() == c, val_pred == c, zero_division=0)) for c in new_classes}
checks = [
    {"check": "Old-class macro-F1 drop within limit", "value": f1_before - f1_after,
     "limit": args.max_old_f1_drop, "pass": f1_after >= f1_before - args.max_old_f1_drop},
    {"check": "Normal false-alarm rise within limit", "value": fpr_after - fpr_before,
     "limit": args.max_normal_fpr_rise, "pass": fpr_after <= fpr_before + args.max_normal_fpr_rise},
]
checks.extend({"check": f"Recall for new class {c}", "value": v, "limit": args.min_new_recall, "pass": v >= args.min_new_recall}
              for c, v in new_recall.items())
promote = all(x["pass"] for x in checks)

out = os.path.join(args.registry, args.version)
os.makedirs(out, exist_ok=True)
joblib.dump(rf, os.path.join(out, "rf_pipeline.joblib"), compress=3)
xgb.save_model(os.path.join(out, "xgb_model.json"))
joblib.dump(encoder, os.path.join(out, "xgb_label_encoder.joblib"), compress=3)
for name in ("autoencoder.keras", "autoencoder_preprocessing.joblib"):
    src = os.path.join(args.bundle, name)
    if os.path.isfile(src):
        import shutil; shutil.copy2(src, os.path.join(out, name))
old_meta = dict(meta)
old_meta.update({"model_version": args.version, "built": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "known_classes": sorted(set(classes) | set(new_classes)), "new_classes": new_classes,
                 "unknown_threshold": threshold, "rf_unknown_threshold": threshold,
                 "xgb_unknown_threshold": threshold, "gate": "promote" if promote else "reject",
                 "adapted_from": meta["model_version"], "trained_on": list(meta.get("trained_on", [])) + ["analyst_reviewed_live_flows"]})
with open(os.path.join(out, "metadata.json"), "w", encoding="utf-8") as f: json.dump(old_meta, f, indent=2)
replay2 = pd.concat([replay[features + ["Label"]], Rtrain[features + ["Label"]]], ignore_index=True)
replay2.to_csv(os.path.join(out, "replay_train.csv.gz"), index=False, compression="gzip")
old_val.to_csv(os.path.join(out, "old_validation.csv.gz"), index=False, compression="gzip")
report = {"gate": "promote" if promote else "reject", "checks": checks,
          "summary": f"Adapted from {meta['model_version']} using analyst-confirmed classes {', '.join(new_classes)}; simulated labels excluded.",
          "review_counts": {str(k): int(v) for k, v in counts.items()}, "new_class_recall": new_recall,
          "old_macro_f1_before": f1_before, "old_macro_f1_after": f1_after}
with open(os.path.join(out, "gate_report.json"), "w", encoding="utf-8") as f: json.dump(report, f, indent=2)
with open(os.path.join(out, "registry_info.json"), "w", encoding="utf-8") as f:
    json.dump({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "gate": report["gate"], "notes": report["summary"]}, f, indent=2)
with engine.begin() as c:
    c.execute(text("INSERT INTO adaptation_events (old_version, candidate_version, decision, metrics) "
                   "VALUES (:old, :new, :decision, :metrics)"),
              {"old": meta["model_version"], "new": args.version,
               "decision": "promoted" if promote else "rejected", "metrics": json.dumps(report)})
engine.dispose()
print(json.dumps(report, indent=2))
