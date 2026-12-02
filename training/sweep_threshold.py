"""Threshold sweep + label-free recalibration test for the models_noDoS package."""
import argparse, json, os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

ap = argparse.ArgumentParser()
ap.add_argument("--ids2025", required=True)
ap.add_argument("--pkg", default="models_noDoS")
args = ap.parse_args()
SEED = 42
P = args.pkg

FEATURES = json.load(open(os.path.join(P, "features.json")))
meta = json.load(open(os.path.join(P, "metadata.json")))
imp = joblib.load(os.path.join(P, "imputer.joblib"))
scaler = joblib.load(os.path.join(P, "scaler.joblib"))
rf = joblib.load(os.path.join(P, "rf.joblib"))
xgb = joblib.load(os.path.join(P, "xgb.joblib"))
ae = keras.models.load_model(os.path.join(P, "autoencoder.keras"))
thr99 = json.load(open(os.path.join(P, "thresholds.json")))["threshold_99"]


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


def prep(d):
    return imp.transform(d[FEATURES].replace([np.inf, -np.inf], np.nan).astype("float64"))


def err(X, sc):
    Z = np.clip(sc.transform(X), -10, 10).astype("float32")
    return np.mean((Z - ae.predict(Z, batch_size=2048, verbose=0)) ** 2, axis=1)


# ---- rebuild the same IDS2025 split used in training ----
p = args.ids2025
df = pd.read_excel(p) if p.lower().endswith((".xlsx", ".xls")) else pd.read_csv(p, low_memory=False, encoding_errors="replace")
df.columns = df.columns.astype(str).str.strip().str.replace(r"\s+", "_", regex=True)
TARGET = "newLabel" if "newLabel" in df.columns else next(c for c in df.columns if "label" in c.lower())
df["Label"] = df[TARGET].map(norm2025)
for c in FEATURES:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
known = df[(df.Label != "DoS/DDoS") & df.Label.notna()].drop_duplicates(subset=FEATURES + ["Label"])
train, rest = train_test_split(known, test_size=0.30, stratify=known.Label, random_state=SEED)
val, test = train_test_split(rest, test_size=0.50, stratify=rest.Label, random_state=SEED)
if len(test) != meta["n_test"]:
    print("WARNING: rebuilt split differs from the training run (", len(test), "vs", meta["n_test"], "); IDS2025 numbers are approximate")

# ---- load IDS2018 sample + held-out DoS saved by train_nodos.py ----
a = pd.read_csv(os.path.join(P, "ids2018_aligned_sample.csv.gz"), low_memory=False).reset_index(drop=True)
a["source_file"] = a["source_file"].str.split("_").str[0]
dos = pd.read_csv(os.path.join(P, "held_out_dos.csv.gz"), low_memory=False)

Xa = prep(a)
cl = (rf.predict_proba(Xa)[:, 1] >= 0.5) | (xgb.predict_proba(Xa)[:, 1] >= 0.5)
e_base = err(Xa, scaler)
e_val = err(prep(val[val.Label == "Normal"]), scaler)
e_tn = err(prep(test[test.Label == "Normal"]), scaler)
e_dos = err(prep(dos), scaler)
attack_mask = (a.Label != "Normal").values
ALL = np.ones(len(a), bool)


def pct(flag, mask):
    d = a.loc[mask, ["source_file", "Label"]].copy()
    d["f"] = flag[mask]
    return (d.groupby(["source_file", "Label"])["f"].mean() * 100).round(1)


def auc_by_file(e, mask):
    out = {}
    for f, g in a[mask].groupby("source_file"):
        out[f] = round(roc_auc_score((g.Label != "Normal").values, e[g.index.values]), 3)
    return out


# ================= EXPERIMENT 1: threshold sweep =================
print("\n=== EXPERIMENT 1: autoencoder alarm threshold sweep (set from IDS2025 validation normals) ===")
cols = []
for q in (90, 95, 99, 99.9):
    t = np.percentile(e_val, q)
    print(f"p{q}: threshold {t:.4f} | IDS2025 normal false alarms {(e_tn > t).mean()*100:.1f}% | "
          f"IDS2025 unseen DoS caught by autoencoder {(e_dos > t).mean()*100:.1f}%")
    cols.append(pct(cl | (e_base > t), ALL).rename("p" + str(q)))
print("\nIDS2018 flagged % (classifiers OR autoencoder), by file and class:")
print(pd.concat(cols, axis=1).to_string())

auc25 = roc_auc_score(np.r_[np.zeros(len(e_tn)), np.ones(len(e_dos))], np.r_[e_tn, e_dos])
print(f"\nAUROC of autoencoder error (1.0 = perfect, 0.5 = coin flip)")
print(f"  IDS2025 unseen DoS vs normal: {auc25:.3f}")
print("  IDS2018 per file (original scaler):", auc_by_file(e_base, ALL))

# ================= EXPERIMENT 2: recalibrate on normal IDS2018 traffic =================
rng = np.random.RandomState(SEED)
norm_idx = np.where(~attack_mask)[0]
rng.shuffle(norm_idx)
for N in (500, 2000, 5000):
    cal = norm_idx[:N]
    ev = np.ones(len(a), bool)
    ev[cal] = False
    thr_t = np.percentile(e_base[cal], 99)
    sc2 = StandardScaler().fit(Xa[cal])
    e2 = err(Xa, sc2)
    thr_s = np.percentile(e2[cal], 99)
    tab = pd.concat([
        pct(cl | (e_base > thr99), ev).rename("original"),
        pct(cl | (e_base > thr_t), ev).rename("new_threshold"),
        pct(cl | (e2 > thr_s), ev).rename("new_scaler+threshold"),
    ], axis=1)
    print(f"\n=== EXPERIMENT 2: recalibrated on {N} normal IDS2018 flows; flagged % on the remaining flows ===")
    print(tab.to_string())
    print("  AUROC per file | original scaler:", auc_by_file(e_base, ev), "| new scaler:", auc_by_file(e2, ev))