"""Build a model bundle in the folder layout that main.py loads, and verify it scores exactly like the offline experiments."""
import argparse, copy, json, os, time, warnings
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from tensorflow import keras

warnings.filterwarnings("ignore", message="X has feature names")
ap = argparse.ArgumentParser()
ap.add_argument("--version", required=True)
ap.add_argument("--pkg", default="models_noDoS")
ap.add_argument("--rf", default="")
ap.add_argument("--xgb", default="")
ap.add_argument("--registry", default=os.path.join("..", "registry"))
ap.add_argument("--live", default=os.path.join("..", "backend", "IDS_Project"))
ap.add_argument("--gate", default="")
ap.add_argument("--notes", default="")
ap.add_argument("--verify-rows", type=int, default=3000)
args = ap.parse_args()
P = args.pkg
B = os.path.join(args.registry, args.version)
if os.path.exists(B):
    raise SystemExit("Bundle %s already exists. Use a new --version or delete that folder." % B)
for d in ("models", "preprocessing", "configuration"):
    os.makedirs(os.path.join(B, d))

FEATS = json.load(open(os.path.join(P, "features.json")))
NAMES = [f.replace("_", " ") for f in FEATS]
imp0 = joblib.load(os.path.join(P, "imputer.joblib"))
sc0 = joblib.load(os.path.join(P, "scaler.joblib"))
ae0 = keras.models.load_model(os.path.join(P, "autoencoder.keras"))
th = json.load(open(os.path.join(P, "thresholds.json")))
THR = th["threshold_99"]


def load_xgb(path):
    if path.lower().endswith(".json"):
        m = xgb.XGBClassifier()
        m.load_model(path)
        return m
    return joblib.load(path)


rf_src = args.rf or os.path.join(P, "rf.joblib")
xg_src = args.xgb or os.path.join(P, "xgb.joblib")
rf, xg = joblib.load(rf_src), load_xgb(xg_src)

# preprocessing without stored column names (main.py passes space-style names)
imp, sc = copy.deepcopy(imp0), copy.deepcopy(sc0)
for o in (imp, sc):
    if hasattr(o, "feature_names_in_"):
        del o.feature_names_in_

# autoencoder that clips scaled values to [-10, 10] internally, so main.py's error formula
# (which does not clip) gives the same error as our experiments
n = len(FEATS)
inp = keras.Input(shape=(n,))
x = keras.layers.Rescaling(1.0, offset=10.0)(inp)
x = keras.layers.ReLU(max_value=20.0)(x)
clipped = keras.layers.Rescaling(1.0, offset=-10.0)(x)
recon = ae0(clipped)
spill = keras.layers.Subtract()([inp, clipped])
ae = keras.Model(inp, keras.layers.Add()([recon, spill]))

M, PRE, CFG = (os.path.join(B, d) for d in ("models", "preprocessing", "configuration"))
joblib.dump(rf, os.path.join(M, "random_forest.joblib"), compress=3)
xg.save_model(os.path.join(M, "xgboost.json"))
ae.save(os.path.join(M, "autoencoder.keras"))
joblib.dump(imp, os.path.join(PRE, "imputer.joblib"))
joblib.dump(sc, os.path.join(PRE, "scaler.joblib"))
json.dump(NAMES, open(os.path.join(CFG, "feature_names.json"), "w"), indent=1)
json.dump({"threshold_95": th["threshold_95"], "threshold_99": THR, "selected_threshold": "threshold_99"},
          open(os.path.join(CFG, "thresholds.json"), "w"), indent=1)
built = time.strftime("%Y-%m-%d %H:%M")
json.dump({"model_version": args.version, "trained_on": "IDS2025 without DoS/DDoS", "notes": args.notes, "built": built},
          open(os.path.join(CFG, "model_metadata.json"), "w"), indent=1)
json.dump({"version": args.version, "created": built, "gate": args.gate, "notes": args.notes,
           "rf_source": rf_src, "xgb_source": xg_src}, open(os.path.join(B, "registry_info.json"), "w"), indent=1)

# ---------- verify: load the files from disk the way main.py does ----------
rf_b = joblib.load(os.path.join(M, "random_forest.joblib"))
xg_b = xgb.XGBClassifier()
xg_b.load_model(os.path.join(M, "xgboost.json"))
ae_b = keras.models.load_model(os.path.join(M, "autoencoder.keras"))
imp_b, sc_b = joblib.load(os.path.join(PRE, "imputer.joblib")), joblib.load(os.path.join(PRE, "scaler.joblib"))
names_b = json.load(open(os.path.join(CFG, "feature_names.json")))


def his_pipeline(rows):
    df = rows.rename(columns=lambda c: c.replace("_", " ")).reindex(columns=names_b)
    df = df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    Xi = pd.DataFrame(imp_b.transform(df), columns=names_b)
    Xs = sc_b.transform(Xi)
    known = (rf_b.predict(Xi) == 1) | (xg_b.predict(Xi) == 1)
    err = np.mean((Xs - ae_b(Xs, training=False).numpy()) ** 2, axis=1)
    return known | (err > THR), err


def reference(rows):
    X = imp0.transform(rows[FEATS].replace([np.inf, -np.inf], np.nan).astype("float64"))
    Z = np.clip(sc0.transform(X), -10, 10).astype("float32")
    err = np.mean((Z - ae0.predict(Z, verbose=0)) ** 2, axis=1)
    known = (rf.predict(X) == 1) | (xg.predict(X) == 1)
    return known | (err > THR), err


a = pd.read_csv(os.path.join(P, "ids2018_aligned_sample.csv.gz"), low_memory=False)
rows = a.sample(min(args.verify_rows, len(a)), random_state=1)[FEATS]
fb, eb = his_pipeline(rows)
fr, er = reference(rows)
agree = float((fb == fr).mean() * 100)
diff = np.abs(eb - er)
print("\nVERIFICATION on %d IDS2018 flows (the bundle, loaded from disk the way main.py loads it, versus the experiment code)" % len(rows))
print("  same flagged / not-flagged decision: %.2f%% (%d flows differ)" % (agree, int((fb != fr).sum())))
print("  reconstruction error: max difference %.6f | 99th percentile of differences %.6f" % (diff.max(), np.percentile(diff, 99)))
print("  RESULT:", "OK" if agree >= 99.9 else "MISMATCH, do not use this bundle yet; paste this output")

lf = os.path.join(args.live, "configuration", "feature_names.json")
if os.path.isfile(lf):
    live = {f.replace(" ", "_") for f in json.load(open(lf))}
    mine = set(FEATS)
    print("\nFEATURES: live bundle %d | this bundle %d | in both %d" % (len(live), len(mine), len(live & mine)))
    print("  only in the live bundle:", sorted(live - mine))
    print("  only in this bundle:", sorted(mine - live))
print("\nBundle written to", os.path.abspath(B))