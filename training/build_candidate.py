"""Build a candidate model from analyst-confirmed flows (MySQL review_labels), apply the promotion gate, register a bundle."""
import argparse, json, os, shutil, subprocess, sys, time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine, text
from tensorflow import keras
from xgboost import XGBClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--ids2025", required=True)
ap.add_argument("--pkg", default="models_noDoS")
ap.add_argument("--db", default="mysql+pymysql://root:@127.0.0.1:3306/nids")
ap.add_argument("--registry", default=os.path.join("..", "registry"))
ap.add_argument("--live", default=os.path.join("..", "backend", "IDS_Project"))
ap.add_argument("--version", required=True)
ap.add_argument("--min-per-class", type=int, default=50)
ap.add_argument("--val-frac", type=float, default=0.4)
ap.add_argument("--replay-frac", type=float, default=0.5)
ap.add_argument("--new-weight", type=float, default=5.0)
ap.add_argument("--tol-fa", type=float, default=1.0)
ap.add_argument("--tol-recall", type=float, default=1.0)
ap.add_argument("--tol-net-fa", type=float, default=1.0)
ap.add_argument("--min-gain", type=float, default=5.0)
args = ap.parse_args()
SEED = 42
P = args.pkg
HERE = os.path.dirname(os.path.abspath(__file__))

FEATURES = json.load(open(os.path.join(P, "features.json")))
imp = joblib.load(os.path.join(P, "imputer.joblib"))
scaler = joblib.load(os.path.join(P, "scaler.joblib"))
rf0 = joblib.load(os.path.join(P, "rf.joblib"))
xgb0 = joblib.load(os.path.join(P, "xgb.joblib"))
ae = keras.models.load_model(os.path.join(P, "autoencoder.keras"))
THR = json.load(open(os.path.join(P, "thresholds.json")))["threshold_99"]


def prep_df(d):
    d = d.reindex(columns=FEATURES).apply(pd.to_numeric, errors="coerce")
    return imp.transform(d.replace([np.inf, -np.inf], np.nan).astype("float64"))


def norm2025(v):
    s = str(v).strip().lower().replace("_", " ").replace("-", " ")
    if s in {"benign", "normal"}: return "Normal"
    if "bot" in s: return "Botnet"
    if "brute" in s or "patator" in s: return "Brute Force"
    if "ddos" in s or s.startswith("dos ") or s == "dos": return "DoS/DDoS"
    if "portscan" in s or "port scan" in s: return "PortScan"
    if "web attack" in s or "xss" in s or "sql injection" in s: return "Web Attack"
    if "infiltration" in s: return "Infiltration"
    if "heartbleed" in s: return "Heartbleed"
    return s.title()


def err(X):
    Z = np.clip(scaler.transform(X), -10, 10).astype("float32")
    return np.mean((Z - ae.predict(Z, batch_size=2048, verbose=0)) ** 2, axis=1)


def mk(X, y):
    return {"X": X, "e": err(X), "y": y}


def flagged(models, E):
    rf, xg = models
    return (rf.predict_proba(E["X"])[:, 1] >= 0.5) | (xg.predict_proba(E["X"])[:, 1] >= 0.5) | (E["e"] > THR)


def rate(models, E):
    f = flagged(models, E)
    a = E["y"] == 1
    return {"attack": float(f[a].mean() * 100) if a.any() else None,
            "normal": float(f[~a].mean() * 100) if (~a).any() else None,
            "n_attack": int(a.sum()), "n_normal": int((~a).sum())}


# ---------- 1. analyst-confirmed flows from MySQL ----------
engine = create_engine(args.db)
with engine.connect() as c:
    rv = c.execute(text("SELECT r.label, r.source, f.features FROM review_labels r "
                        "JOIN flows f ON f.flow_id = r.flow_id WHERE f.features IS NOT NULL AND r.source='analyst'")).fetchall()
    n_sim = int(c.execute(text("SELECT COUNT(*) FROM review_labels WHERE source='simulated'")).scalar() or 0)
feats = [json.loads(r[2]) if isinstance(r[2], str) else r[2] for r in rv]
yrev = np.array([1 if r[0] == "attack" else 0 for r in rv])
Rdf = pd.DataFrame(feats).reindex(columns=FEATURES)
cover = float(Rdf.apply(pd.to_numeric, errors="coerce").notna().mean(axis=1).mean() * 100)
print("Analyst-confirmed flows: %d (%d attack, %d normal). Simulated labels excluded: %d. Feature coverage %.0f%%" %
      (len(yrev), int(yrev.sum()), int((yrev == 0).sum()), n_sim, cover))
if int(yrev.sum()) < args.min_per_class or int((yrev == 0).sum()) < args.min_per_class:
    raise SystemExit("Not enough confirmed flows (need %d of each class)." % args.min_per_class)
if cover < 50:
    print("WARNING: less than half of the model's features are present in these flows; missing values are filled with training medians.")
Xrev = prep_df(Rdf)
Xr_tr, Xr_va, yr_tr, yr_va = train_test_split(Xrev, yrev, test_size=args.val_frac, stratify=yrev, random_state=SEED)
print("Split: %d for training the candidate, %d held back for the gate" % (len(yr_tr), len(yr_va)))

# ---------- 2. old traffic (cached after the first run) ----------
cache = os.path.join(P, "old_cache.npz")
if not os.path.isfile(cache):
    print("Building the old-traffic cache from the IDS2025 file (first time only, a few minutes)...")
    p = args.ids2025
    df = pd.read_excel(p) if p.lower().endswith((".xlsx", ".xls")) else pd.read_csv(p, low_memory=False, encoding_errors="replace")
    df.columns = df.columns.astype(str).str.strip().str.replace(r"\s+", "_", regex=True)
    target = "newLabel" if "newLabel" in df.columns else next(c for c in df.columns if "label" in c.lower())
    df["Label"] = df[target].map(norm2025)
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
    known = df[(df.Label != "DoS/DDoS") & df.Label.notna()].drop_duplicates(subset=FEATURES + ["Label"])
    tr, rest = train_test_split(known, test_size=0.30, stratify=known.Label, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=rest.Label, random_state=SEED)
    yb = lambda d: (d.Label != "Normal").astype(int).values
    np.savez_compressed(cache, Xtr=prep_df(tr), ytr=yb(tr), Xva=prep_df(va), yva=yb(va), Xte=prep_df(te), yte=yb(te))
z = np.load(cache)
Xtr, ytr = z["Xtr"], z["ytr"]
old_val, old_test = mk(z["Xva"], z["yva"]), mk(z["Xte"], z["yte"])
new_val = mk(Xr_va, yr_va)
print("Old traffic: train %d | val %d | test %d" % (len(ytr), len(old_val["y"]), len(old_test["y"])))

# ---------- 3. candidate ----------
rng = np.random.RandomState(SEED)
idx = rng.choice(len(Xtr), int(len(Xtr) * args.replay_frac), replace=False)
X = np.vstack([Xtr[idx], Xr_tr])
y = np.r_[ytr[idx], yr_tr]
w = np.r_[np.ones(len(idx)), np.full(len(yr_tr), args.new_weight)]
rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, class_weight="balanced_subsample", random_state=SEED).fit(X, y, sample_weight=w)
xg = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                   eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=SEED).fit(X, y, sample_weight=w)
base, cand = (rf0, xgb0), (rf, xg)
print("Candidate trained on %d replayed old flows + %d confirmed flows (weight x%s)" % (len(idx), len(yr_tr), args.new_weight))

# ---------- 4. promotion gate (decided on held-back slices) ----------
ov = {"before": rate(base, old_val), "after": rate(cand, old_val)}
nv = {"before": rate(base, new_val), "after": rate(cand, new_val)}
d_fa = ov["after"]["normal"] - ov["before"]["normal"]
d_rec = ov["after"]["attack"] - ov["before"]["attack"]
d_net = nv["after"]["normal"] - nv["before"]["normal"]
gain = nv["after"]["attack"] - nv["before"]["attack"]
checks = [
    {"check": "False alarms on old normal traffic rise by at most %.1f pts" % args.tol_fa, "value": round(d_fa, 2), "pass": bool(d_fa <= args.tol_fa)},
    {"check": "Recall on old attack classes drops by at most %.1f pts" % args.tol_recall, "value": round(d_rec, 2), "pass": bool(d_rec >= -args.tol_recall)},
    {"check": "False alarms on the reviewed normal flows rise by at most %.1f pts" % args.tol_net_fa, "value": round(d_net, 2), "pass": bool(d_net <= args.tol_net_fa)},
    {"check": "Recall on the reviewed attack flows improves by at least %.1f pts" % args.min_gain, "value": round(gain, 2), "pass": bool(gain >= args.min_gain)},
]
ok = all(c["pass"] for c in checks)
print("\nGate (held-back slices: %d reviewed attack / %d reviewed normal, plus old IDS2025 validation):" % (nv["before"]["n_attack"], nv["before"]["n_normal"]))
for c in checks:
    print("  [%s] %s  ->  %+.2f pts" % ("PASS" if c["pass"] else "FAIL", c["check"], c["value"]))
print("  DECISION:", "PROMOTE candidate" if ok else "REJECT candidate (it will be listed but cannot be activated)")
ot = {"before": rate(base, old_test), "after": rate(cand, old_test)}
print("\nOld IDS2025 test slice: attacks flagged %.1f%% -> %.1f%% | normal flagged %.1f%% -> %.1f%%" %
      (ot["before"]["attack"], ot["after"]["attack"], ot["before"]["normal"], ot["after"]["normal"]))
print("Reviewed validation flows: attacks flagged %.1f%% -> %.1f%% | normal flagged %.1f%% -> %.1f%%" %
      (nv["before"]["attack"], nv["after"]["attack"], nv["before"]["normal"], nv["after"]["normal"]))

# ---------- 5. register a bundle ----------
tmp = os.path.join(args.registry, "_tmp_" + args.version)
os.makedirs(tmp, exist_ok=True)
joblib.dump(rf, os.path.join(tmp, "rf.joblib"), compress=3)
xg.save_model(os.path.join(tmp, "xgboost.json"))
notes = "Built from %d analyst-confirmed flows (%d attack, %d normal); simulated labels excluded; replayed old data" % (
    len(yrev), int(yrev.sum()), int((yrev == 0).sum()))
cmd = [sys.executable, "-u", os.path.join(HERE, "build_bundle.py"), "--version", args.version, "--pkg", P,
       "--rf", os.path.join(tmp, "rf.joblib"), "--xgb", os.path.join(tmp, "xgboost.json"), "--registry", args.registry,
       "--live", args.live, "--gate", "promote" if ok else "reject", "--notes", notes]
rc = subprocess.call(cmd, cwd=HERE)
shutil.rmtree(tmp, ignore_errors=True)
if rc != 0:
    raise SystemExit("Bundle build failed (exit code %s)" % rc)
json.dump({"created": time.strftime("%Y-%m-%d %H:%M"), "decision": "promote" if ok else "reject", "checks": checks,
           "summary": "Reviewed flows: %d (%d attack / %d normal), %d%% simulated. Gate slices: %d attack / %d normal." %
                      (len(yrev), int(yrev.sum()), int((yrev == 0).sum()), round(100 * n_sim / max(1, len(yrev))),
                       nv["before"]["n_attack"], nv["before"]["n_normal"])},
          open(os.path.join(args.registry, args.version, "gate_report.json"), "w"), indent=1)
print("\nCANDIDATE %s: %s. Open the Models page to see it." % (args.version, "PROMOTED by the gate" if ok else "REJECTED by the gate"))