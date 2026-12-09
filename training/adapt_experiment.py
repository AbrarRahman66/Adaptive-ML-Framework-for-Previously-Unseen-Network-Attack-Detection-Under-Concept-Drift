"""Gated adaptation: train a candidate on confirmed new-attack flows + replayed old data, then apply a promotion gate."""
import argparse, json, os, time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from tensorflow import keras
from xgboost import XGBClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--ids2025", required=True)
ap.add_argument("--pkg", default="models_noDoS")
ap.add_argument("--day", default="Thursday-15-02")
ap.add_argument("--confirm", type=int, default=500)
ap.add_argument("--replay-frac", type=float, default=0.5)
ap.add_argument("--adapt-frac", type=float, default=0.3)
ap.add_argument("--new-weight", type=float, default=5.0)
ap.add_argument("--tol-fa", type=float, default=1.0)
ap.add_argument("--tol-recall", type=float, default=1.0)
ap.add_argument("--tol-net-fa", type=float, default=1.0)
ap.add_argument("--min-gain", type=float, default=5.0)
ap.add_argument("--ref-attack", type=float, default=66.7)
ap.add_argument("--ref-normal", type=float, default=11.2)
ap.add_argument("--tag", default="")
ap.add_argument("--out", default="")
args = ap.parse_args()
SEED = 42
P = args.pkg
OUT = args.out or os.path.join(P, "adaptation" + args.tag)
os.makedirs(OUT, exist_ok=True)

FEATURES = json.load(open(os.path.join(P, "features.json")))
imp = joblib.load(os.path.join(P, "imputer.joblib"))
scaler = joblib.load(os.path.join(P, "scaler.joblib"))
rf0 = joblib.load(os.path.join(P, "rf.joblib"))
xgb0 = joblib.load(os.path.join(P, "xgb.joblib"))
ae = keras.models.load_model(os.path.join(P, "autoencoder.keras"))
THR = json.load(open(os.path.join(P, "thresholds.json")))["threshold_99"]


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


def err(X):
    Z = np.clip(scaler.transform(X), -10, 10).astype("float32")
    return np.mean((Z - ae.predict(Z, batch_size=2048, verbose=0)) ** 2, axis=1)


def to_set(df):
    X = prep(df)
    return {"X": X, "err": err(X), "y": (df.Label != "Normal").astype(int).values, "lab": df.Label.values}


# ---------- rebuild the same IDS2025 split used in training ----------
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
Xtr, ytr = prep(train), (train.Label != "Normal").astype(int).values
old_val, old_test = to_set(val), to_set(test)
print("IDS2025 old classes: train", len(train), "| val", len(val), "| test", len(test))

# ---------- DoS held out of training (IDS2025) ----------
dos = pd.read_csv(os.path.join(P, "held_out_dos.csv.gz"), low_memory=False).drop_duplicates(subset=FEATURES)
dos["Label"] = "DoS/DDoS"
dos = dos.sample(frac=1, random_state=SEED)
dos_tr, dos_rest = train_test_split(dos, train_size=0.5, random_state=SEED)
dos_va, dos_te = train_test_split(dos_rest, train_size=0.4, random_state=SEED)
print("IDS2025 DoS (unique): adapt-train", len(dos_tr), "| val", len(dos_va), "| test", len(dos_te))

# ---------- IDS2018 day, in time order ----------
a = pd.read_csv(os.path.join(P, "ids2018_aligned_sample.csv.gz"), low_memory=False)
day = a[a["source_file"].str.startswith(args.day)].copy()
day["Timestamp"] = pd.to_datetime(day["Timestamp"], errors="coerce")
day = day.dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)
print("IDS2018", args.day, ":", len(day), "flows,", int((day.Label != "Normal").sum()), "attacks")

atk_t = day.loc[day.Label != "Normal", "Timestamp"].values
cut = pd.Timestamp(atk_t[int(len(atk_t) * args.adapt_frac)])
win, post = day[day.Timestamp < cut], day[day.Timestamp >= cut]
half = args.confirm // 2
w_atk, w_nor = win[win.Label != "Normal"], win[win.Label == "Normal"]
conf = pd.concat([w_atk.sample(min(len(w_atk), half), random_state=SEED), w_nor.sample(min(len(w_nor), half), random_state=SEED)])
pv, pt = train_test_split(post, test_size=0.7, stratify=(post.Label != "Normal"), random_state=SEED)
print("IDS2018 review window ends at", cut, "| confirmed:", int((conf.Label != "Normal").sum()), "attack +",
      int((conf.Label == "Normal").sum()), "normal | later period val/test:", len(pv), "/", len(pt))


def flagged(models, E):
    rf, xg = models
    return (rf.predict_proba(E["X"])[:, 1] >= 0.5) | (xg.predict_proba(E["X"])[:, 1] >= 0.5) | (E["err"] > THR)


def rates(models, E):
    f = flagged(models, E)
    atk = E["y"] == 1
    return {"attack": float(f[atk].mean() * 100) if atk.any() else None,
            "normal": float(f[~atk].mean() * 100) if (~atk).any() else None,
            "n_attack": int(atk.sum()), "n_normal": int((~atk).sum())}


def per_class(models, E):
    f = flagged(models, E)
    return {l: round(float(f[E["lab"] == l].mean() * 100), 1) for l in sorted(set(E["lab"])) if l != "Normal"}


def fit_candidate(Xn, yn):
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(Xtr), int(len(Xtr) * args.replay_frac), replace=False)
    X = np.vstack([Xtr[idx], Xn])
    y = np.r_[ytr[idx], yn]
    w = np.r_[np.ones(len(idx)), np.full(len(Xn), args.new_weight)]
    rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, class_weight="balanced_subsample", random_state=SEED).fit(X, y, sample_weight=w)
    xg = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                       eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=SEED).fit(X, y, sample_weight=w)
    return (rf, xg), len(idx)


def gate(res):
    ov, tv, nv = res["old_val"], res["target_val"], res["net_val"]
    d_fa = ov["after"]["normal"] - ov["before"]["normal"]
    d_rec = ov["after"]["attack"] - ov["before"]["attack"]
    gain = tv["after"]["attack"] - tv["before"]["attack"]
    d_net = nv["after"]["normal"] - nv["before"]["normal"]
    checks = [
        {"check": "False alarms on old normal traffic rise by at most %.1f pts" % args.tol_fa, "value": round(d_fa, 2), "pass": bool(d_fa <= args.tol_fa)},
        {"check": "Recall on old attack classes drops by at most %.1f pts" % args.tol_recall, "value": round(d_rec, 2), "pass": bool(d_rec >= -args.tol_recall)},
        {"check": "False alarms on the new network's normal traffic rise by at most %.1f pts" % args.tol_net_fa, "value": round(d_net, 2), "pass": bool(d_net <= args.tol_net_fa)},
        {"check": "Recall on the new attack improves by at least %.1f pts" % args.min_gain, "value": round(gain, 2), "pass": bool(gain >= args.min_gain)},
    ]
    return all(c["pass"] for c in checks), checks


def run_arm(key, title, Xn, yn, sets):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)
    cand, n_replay = fit_candidate(Xn, yn)
    base = (rf0, xgb0)
    res = {nm: {"before": rates(base, E), "after": rates(cand, E)} for nm, E in sets.items()}
    ok, checks = gate(res)
    print("Candidate trained on %d replayed old flows + %d confirmed flows (weight x%s)" % (n_replay, len(Xn), args.new_weight))
    print("\nGate (decided on validation slices):")
    for c in checks:
        print("  [%s] %s  ->  %+.2f pts" % ("PASS" if c["pass"] else "FAIL", c["check"], c["value"]))
    print("  DECISION:", "PROMOTE candidate" if ok else "REJECT candidate (keep current model)")
    return {"key": key, "title": title, "n_confirmed": int(len(Xn)), "n_replay": int(n_replay), "results": res,
            "per_class_old": {"before": per_class(base, old_test), "after": per_class(cand, old_test)},
            "gate": {"decision": "promote" if ok else "reject", "checks": checks}}, cand


def show(arm, rows):
    r = arm["results"]
    print("\nResults on untouched test slices (flagged %):")
    print("  %-56s %7s %7s %7s" % ("", "before", "after", "change"))
    for name, key, field in rows:
        b, a_ = r[key]["before"][field], r[key]["after"][field]
        if b is None or a_ is None:
            continue
        print("  %-56s %7.1f %7.1f %+7.1f" % (name, b, a_, a_ - b))
    pc = arm["per_class_old"]
    print("  Old attack classes, flagged % (IDS2025 test), before -> after:")
    for k in pc["before"]:
        print("     %-14s %5.1f -> %5.1f" % (k, pc["before"][k], pc["after"][k]))


def save(arm, cand):
    d = os.path.join(OUT, arm["key"])
    os.makedirs(d, exist_ok=True)
    joblib.dump(cand[0], os.path.join(d, "rf.joblib"), compress=3)
    cand[1].save_model(os.path.join(d, "xgboost.json"))


OLD_ROWS = [("Old attack classes flagged (IDS2025 test)", "old_test", "attack"),
            ("Normal traffic flagged = false alarms (IDS2025 test)", "old_test", "normal")]

# ---------- ARM A: confirmed IDS2025 DoS flows ----------
setsA = {"old_val": old_val, "old_test": old_test, "target_val": to_set(dos_va), "target_test": to_set(dos_te),
         "transfer": to_set(day), "net_val": to_set(w_nor)}
armA, candA = run_arm("armA", "ARM A: adapt on confirmed IDS2025 DoS/DDoS, check transfer to IDS2018", prep(dos_tr), np.ones(len(dos_tr), int), setsA)
show(armA, OLD_ROWS + [("New attack: IDS2025 DoS test flagged", "target_test", "attack"),
                       ("IDS2018 DoS day: DoS flagged", "transfer", "attack"),
                       ("IDS2018 DoS day: Normal flagged = false alarms", "transfer", "normal")])
save(armA, candA)

# ---------- ARM B: analyst review of the early part of the IDS2018 day ----------
pvS = to_set(pv)
setsB = {"old_val": old_val, "old_test": old_test, "target_val": pvS, "target_test": to_set(pt), "net_val": pvS}
armB, candB = run_arm("armB", "ARM B: analyst confirms early IDS2018 flows, test on the later period", prep(conf), (conf.Label != "Normal").astype(int).values, setsB)
show(armB, OLD_ROWS + [("Later period: DoS flagged (IDS2018)", "target_test", "attack"),
                       ("Later period: Normal flagged = false alarms (IDS2018)", "target_test", "normal")])
save(armB, candB)

print("\nReference: the live model (trained WITH DoS) on the IDS2018 DoS day flags %.1f%% of DoS and %.1f%% of normal flows."
      % (args.ref_attack, args.ref_normal))

out = {"created": time.strftime("%Y-%m-%d %H:%M"), "day": args.day,
       "settings": {"confirm": args.confirm, "replay_frac": args.replay_frac, "adapt_frac": args.adapt_frac, "new_weight": args.new_weight,
                    "tol_fa": args.tol_fa, "tol_recall": args.tol_recall, "tol_net_fa": args.tol_net_fa, "min_gain": args.min_gain},
       "reference": {"attack": args.ref_attack, "normal": args.ref_normal}, "arms": [armA, armB]}
json.dump(out, open(os.path.join(OUT, "adaptation_results.json"), "w"), indent=1)
print("Saved to", OUT)