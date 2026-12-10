import pandas as pd, numpy as np, json, glob
from sqlalchemy import create_engine

engine = create_engine("mysql+pymysql://root:@localhost/nids")

files = glob.glob("data/**/*.xlsx", recursive=True) + glob.glob("data/**/*.csv", recursive=True)
print("FILES:", files)
frames = []
for f in files:
    part = pd.read_excel(f) if f.endswith("xlsx") else pd.read_csv(f, low_memory=False, encoding_errors="replace")
    part.columns = part.columns.astype(str).str.strip().str.replace(r"\s+", "_", regex=True)
    frames.append(part)
df = pd.concat(frames, ignore_index=True)
print("SHAPE:", df.shape)
print("COLUMNS:", df.columns.tolist())

TARGET = "newLabel" if "newLabel" in df.columns else next(c for c in df.columns if "label" in c.lower())
ts_col = next((c for c in df.columns if "timestamp" in c.lower()), None)
print("LABEL COLUMN:", TARGET, "| TIMESTAMP COLUMN:", ts_col)

def normalize_label(value):
    s = str(value).strip().lower().replace("_", " ").replace("-", " ")
    if s in {"benign", "normal"}: return "Normal"
    if "bot" in s: return "Botnet"
    if "brute" in s or "patator" in s: return "Brute Force"
    if "ddos" in s or s.startswith("dos ") or s == "dos": return "DoS/DDoS"
    if "portscan" in s or "port scan" in s: return "PortScan"
    if "web attack" in s or "xss" in s or "sql injection" in s: return "Web Attack"
    if "infiltration" in s: return "Infiltration"
    if "heartbleed" in s: return "Heartbleed"
    return s.title()

df = df.dropna(subset=[TARGET]).copy()
df["Label"] = df[TARGET].map(normalize_label)
print(df["Label"].value_counts())

skip = {TARGET, "Label", ts_col}
for c in df.columns:
    if c not in skip:
        conv = pd.to_numeric(df[c], errors="coerce")
        ne = df[c].notna().sum()
        if ne and conv.notna().sum() / ne >= 0.90:
            df[c] = conv

feat = [c for c in df.select_dtypes(include=np.number).columns if c not in skip]
df[feat] = df[feat].replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=feat).drop_duplicates()

# cap each class at 5000 rows so rare attacks make it into the sample
df = pd.concat([g.sample(min(len(g), 5000), random_state=1) for _, g in df.groupby("Label")])
print("SAMPLE:", len(df))

out = pd.DataFrame({
    "dataset_id": 1,
    "ts": pd.to_datetime(df[ts_col], errors="coerce").values if ts_col else None,
    "features": [json.dumps(r) for r in df[feat].round(4).to_dict("records")],
    "label": df["Label"].values,
    "is_attack": (df["Label"] != "Normal").values,
    "split": np.random.choice(["train", "test"], size=len(df), p=[0.7, 0.3]),
})
out.to_sql("flows", engine, if_exists="append", index=False, chunksize=5000)
print("LOADED", len(out))