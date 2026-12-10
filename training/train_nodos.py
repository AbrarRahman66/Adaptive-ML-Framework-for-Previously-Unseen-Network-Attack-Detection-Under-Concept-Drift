"""Train RF + XGBoost + autoencoder on IDS2025 WITHOUT DoS/DDoS, then test on held-out DoS and on IDS2018."""
import argparse, json, os
import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
import tensorflow as tf
from tensorflow import keras
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42
np.random.seed(SEED)

ap = argparse.ArgumentParser()
ap.add_argument("--ids2025", required=True)
ap.add_argument("--ids2018", nargs="*", default=[])
ap.add_argument("--ids2018-train", nargs="*", default=[])
ap.add_argument("--out", default="models_noDoS")
ap.add_argument("--exclude", default="DoS/DDoS")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

# IDS2018 column name -> IDS2025 column name
MAP2018 = {
    "Dst Port": "Destination_Port", "Protocol": "Protocol", "Flow Duration": "Flow_Duration",
    "Tot Fwd Pkts": "Total_Fwd_Packets", "Tot Bwd Pkts": "Total_Backward_Packets",
    "TotLen Fwd Pkts": "Total_Length_of_Fwd_Packets", "TotLen Bwd Pkts": "Total_Length_of_Bwd_Packets",
    "Flow Byts/s": "Flow_Bytess", "Flow Pkts/s": "Flow_Packetss",
    "Fwd Pkts/s": "Fwd_Packetss", "Bwd Pkts/s": "Bwd_Packetss",
    "Fwd IAT Tot": "Fwd_IAT_Total", "Bwd IAT Tot": "Bwd_IAT_Total",
    "Fwd Header Len": "Fwd_Header_Length", "Bwd Header Len": "Bwd_Header_Length",
    "Pkt Len Min": "Min_Packet_Length", "Pkt Len Max": "Max_Packet_Length",
    "Pkt Len Mean": "Packet_Length_Mean", "Pkt Len Std": "Packet_Length_Std",
    "Pkt Len Var": "Packet_Length_Variance",
    "Down/Up Ratio": "Down_Up_Ratio", "Pkt Size Avg": "Average_Packet_Size",
    "Fwd Seg Size Avg": "Avg_Fwd_Segment_Size", "Bwd Seg Size Avg": "Avg_Bwd_Segment_Size",
    "Fwd Byts/b Avg": "Fwd_Avg_Bytes_Bulk", "Fwd Pkts/b Avg": "Fwd_Avg_Packets_Bulk",
    "Fwd Blk Rate Avg": "Fwd_Avg_Bulk_Rate",
    "Bwd Byts/b Avg": "Bwd_Avg_Bytes_Bulk", "Bwd Pkts/b Avg": "Bwd_Avg_Packets_Bulk",
    "Bwd Blk Rate Avg": "Bwd_Avg_Bulk_Rate",
    "Subflow Fwd Pkts": "Subflow_Fwd_Packets", "Subflow Fwd Byts": "Subflow_Fwd_Bytes",
    "Subflow Bwd Pkts": "Subflow_Bwd_Packets", "Subflow Bwd Byts": "Subflow_Bwd_Bytes",
    "Init Fwd Win Byts": "Init_Win_bytes_forward", "Init Bwd Win Byts": "Init_Win_bytes_backward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd", "Fwd Seg Size Min": "min_seg_size_forward",
    "CWE Flag Count": "CWE_Flag_Count", "ECE Flag Cnt": "ECE_Flag_Count",
}
for d in ("Fwd", "Bwd"):
    for s in ("Max", "Min", "Mean", "Std"):
        MAP2018[f"{d} Pkt Len {s}"] = f"{d}_Packet_Length_{s}"
    for s in ("Mean", "Std", "Max", "Min"):
        MAP2018[f"{d} IAT {s}"] = f"{d}_IAT_{s}"
    for f in ("PSH", "URG"):
        MAP2018[f"{d} {f} Flags"] = f"{d}_{f}_Flags"
for s in ("Mean", "Std", "Max", "Min"):
    MAP2018[f"Flow IAT {s}"] = f"Flow_IAT_{s}"
    MAP2018[f"Active {s}"] = f"Active_{s}"
    MAP2018[f"Idle {s}"] = f"Idle_{s}"
for f in ("FIN", "SYN", "RST", "PSH", "ACK", "URG"):
    MAP2018[f"{f} Flag Cnt"] = f"{f}_Flag_Count"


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


def norm2018(v):
    s = str(v).strip().lower()
    if s == "benign": return "Normal"
    if "web" in s or "xss" in s or "sql" in s: return "Web Attack"
    if "brute" in s: return "Brute Force"
    if "ddos" in s or s.startswith("dos"): return "DoS/DDoS"
    if "infil" in s: return "Infiltration"
    if s == "bot": return "Botnet"
    return s.title()


# ---------- 1. load IDS2025 ----------
p = args.ids2025
df = pd.read_excel(p) if p.lower().endswith((".xlsx", ".xls")) else pd.read_csv(p, low_memory=False, encoding_errors="replace")
df.columns = df.columns.astype(str).str.strip().str.replace(r"\s+", "_", regex=True)
TARGET = "newLabel" if "newLabel" in df.columns else next(c for c in df.columns if "label" in c.lower())
df["Label"] = df[TARGET].map(norm2025)
df = df.dropna(subset=["Label"])
FEATURES = [c for c in dict.fromkeys(MAP2018.values()) if c in df.columns and c != "Destination_Port"]
for c in FEATURES:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
print("IDS2025 rows:", len(df))
print(df.Label.value_counts())

# -------- 2018
def load_2018(path, benign_frac=0.05, cap=30000):
    parts, first = [], True
    for ch in pd.read_csv(path, chunksize=200_000, low_memory=False, encoding_errors="replace"):
        ch.columns = ch.columns.astype(str).str.strip()
        ch = ch[ch["Label"].astype(str).str.strip() != "Label"]  # repeated header rows
        ts = pd.to_datetime(ch["Timestamp"], dayfirst=True, errors="coerce") if "Timestamp" in ch.columns else pd.Series(pd.NaT, index=ch.index)
        ch = ch.rename(columns=MAP2018)
        if first:
            miss = [c for c in FEATURES if c not in ch.columns]
            print("  features missing in this file:", miss if miss else "none")
            first = False
        X = ch.reindex(columns=FEATURES).apply(pd.to_numeric, errors="coerce")
        X["Label"] = ch["Label"].map(norm2018).values
        X["Timestamp"] = ts.values
        keep = (X["Label"] != "Normal").values | (np.random.rand(len(X)) < benign_frac)
        parts.append(X[keep])
    out = pd.concat(parts, ignore_index=True)
    return pd.concat([g.sample(min(len(g), cap), random_state=SEED) for _, g in out.groupby("Label")], ignore_index=True)

cse_train_parts = []

for path in args.ids2018_train:
    part = load_2018(path, benign_frac=1.0, cap=100_000)
    part["Source_Dataset"] = "CSE-CIC-IDS2018"
    cse_train_parts.append(part)

df["Source_Dataset"] = "IDS2025"

if cse_train_parts:
    cse_train = pd.concat(cse_train_parts, ignore_index=True)
    df = pd.concat([df, cse_train], ignore_index=True, sort=False)

# Keep the same common feature list for every source.
for feature in FEATURES:
    if feature not in df.columns:
        df[feature] = np.nan

df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)

# Keep DoS/DDoS out of fitting and retain it for unknown-attack evaluation.
if args.exclude not in set(df["Label"].dropna().astype(str)):
    raise SystemExit(f"Excluded class {args.exclude!r} is not present in the normalized labels.")
dos = df[df["Label"] == args.exclude].copy()
known = (
    df[df["Label"] != args.exclude]
    .drop_duplicates(subset=FEATURES + ["Label"])
    .copy()
)

# ---------- 2. leave out user selected attack, split ----------
print("\nHeld out", args.exclude + ":", len(dos), "| training pool (no DoS, no duplicates):", len(known))
train, rest = train_test_split(known, test_size=0.30, stratify=known.Label, random_state=SEED)
val, test = train_test_split(rest, test_size=0.50, stratify=rest.Label, random_state=SEED)
FEATURES = [c for c in FEATURES if train[c].notna().any()]
print("Features used:", len(FEATURES), "| train/val/test:", len(train), len(val), len(test))

imp = SimpleImputer(strategy="median").fit(train[FEATURES])


def prep(d):
    return imp.transform(d[FEATURES].replace([np.inf, -np.inf], np.nan).astype("float64"))


def yb(d):
    return (d.Label != "Normal").astype(int).values


Xtr, Xva, Xte = prep(train), prep(val), prep(test)
ytr, yva, yte = yb(train), yb(val), yb(test)

# ---------- 3. models ----------
rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, class_weight="balanced_subsample", random_state=SEED).fit(Xtr, ytr)
xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                    eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=SEED).fit(Xtr, ytr)

scaler = StandardScaler().fit(Xtr[ytr == 0])


def z(X):
    return np.clip(scaler.transform(X), -10, 10).astype("float32")


Zn, Zv = z(Xtr[ytr == 0]), z(Xva[yva == 0])
n = Zn.shape[1]
ae = keras.Sequential([
    keras.layers.Input(shape=(n,)),
    keras.layers.Dense(64, activation="relu"), keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(32, activation="relu"), keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(n),
])
ae.compile(optimizer="adam", loss="mse")
ae.fit(Zn, Zn, validation_data=(Zv, Zv), epochs=60, batch_size=256, verbose=2,
       callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])


def recon(X):
    Z = z(X)
    return np.mean((Z - ae.predict(Z, batch_size=2048, verbose=0)) ** 2, axis=1)


err_val = recon(Xva[yva == 0])
THR95, THR99 = float(np.percentile(err_val, 95)), float(np.percentile(err_val, 99))
print("\nAutoencoder thresholds: 95th =", round(THR95, 4), "| 99th =", round(THR99, 4))


def score(X):
    p_rf, p_xgb, e = rf.predict_proba(X)[:, 1], xgb.predict_proba(X)[:, 1], recon(X)
    attack = (p_rf >= 0.5) | (p_xgb >= 0.5)
    odd = (~attack) & (e > THR99)
    verdict = np.where(attack, "known_attack", np.where(odd, "unseen_anomaly", "benign"))
    return p_rf, p_xgb, e, verdict


def report(title, labels, verdict, fname):
    t = pd.crosstab(pd.Series(np.asarray(labels), name="true label"), pd.Series(np.asarray(verdict), name="verdict"))
    for c in ("known_attack", "unseen_anomaly", "benign"):
        if c not in t.columns:
            t[c] = 0
    t = t[["known_attack", "unseen_anomaly", "benign"]]
    t["n"] = t.sum(axis=1)
    t["flagged_%"] = ((t.known_attack + t.unseen_anomaly) / t.n * 100).round(1)
    print("\n=== " + title + " ===\n" + t.to_string())
    t.to_csv(os.path.join(args.out, fname))


# ---------- 4. evaluate on IDS2025 test ----------
_, _, _, v_te = score(Xte)
print("\n--- IDS2025 held-out test (attack vs normal, hybrid) ---")
print(classification_report(yte, (v_te != "benign").astype(int), target_names=["normal", "attack"], digits=3))
report("IDS2025 test, by class (Normal row = false alarm rate)", test.Label, v_te, "report_ids2025_test.csv")

# ---------- 5. the never-seen DoS/DDoS from IDS2025 ----------
prf, pxg, ed, vd = score(prep(dos))
print("\n=== " + args.exclude + " from IDS2025 (never seen in training) ===")
print("RF flags {:.1f}% | XGBoost flags {:.1f}% | autoencoder flags {:.1f}% | hybrid flags {:.1f}%".format(
    (prf >= .5).mean() * 100, (pxg >= .5).mean() * 100, (ed > THR99).mean() * 100, (vd != "benign").mean() * 100))

# ---------- 6. cross-dataset: IDS2018 ----------
aligned = []
for path in args.ids2018:
    name = os.path.basename(path)
    print("\nLoading", name)
    s = load_2018(path)
    _, _, _, v = score(prep(s))
    report("IDS2018: " + name, s.Label, v, "report_ids2018_" + name.split("_")[0] + ".csv")
    s["source_file"] = name
    aligned.append(s)
if aligned:
    pd.concat(aligned, ignore_index=True).to_csv(os.path.join(args.out, "ids2018_aligned_sample.csv.gz"), index=False)

# ---------- 7. save the package ----------
joblib.dump(rf, os.path.join(args.out, "rf.joblib"))
joblib.dump(xgb, os.path.join(args.out, "xgb.joblib"))
joblib.dump(imp, os.path.join(args.out, "imputer.joblib"))
joblib.dump(scaler, os.path.join(args.out, "scaler.joblib"))
ae.save(os.path.join(args.out, "autoencoder.keras"))
json.dump(FEATURES, open(os.path.join(args.out, "features.json"), "w"), indent=1)
json.dump(
    {
        "threshold_95": THR95,
        "threshold_99": THR99,
        "selected_threshold": "threshold_99",
    },
    open(os.path.join(args.out, "thresholds.json"), "w"),
    indent=1,
)
json.dump(
    {
        "model_version": "v1",
        "trained_on": sorted(train["Source_Dataset"].dropna().astype(str).unique().tolist()),
        "excluded_classes": [args.exclude],
        "seed": SEED,
        "n_features": len(FEATURES),
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "versions": {
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "tensorflow": tf.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    },
    open(os.path.join(args.out, "metadata.json"), "w"),
    indent=1,
)
# Keep training data for replay during reviewed adaptation.
train[FEATURES + ["Label"]].to_csv(
    os.path.join(args.out, "replay_train.csv.gz"),
    index=False,
    compression="gzip",
)
# Keep validation data for the adaptation retention gate.
val[FEATURES + ["Label"]].to_csv(
    os.path.join(args.out, "old_validation.csv.gz"),
    index=False,
    compression="gzip",
)
dos[FEATURES + ["Label"]].to_csv(
    os.path.join(args.out, "held_out_" + args.exclude.lower().replace("/", "_").replace(" ", "_") + ".csv.gz"),
    index=False,
    compression="gzip",
)
print("\nSaved everything to", args.out)
