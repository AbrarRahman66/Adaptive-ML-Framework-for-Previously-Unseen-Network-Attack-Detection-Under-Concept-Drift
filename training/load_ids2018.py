"""Load the aligned IDS2018 sample into MySQL sorted by timestamp, so flow_id order == time order."""
import argparse, json, os
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

ap = argparse.ArgumentParser()
ap.add_argument("--pkg", default="models_noDoS")
ap.add_argument("--per-class", type=int, default=3000)
ap.add_argument("--db", default="mysql+pymysql://root:@127.0.0.1:3306/nids")
ap.add_argument("--live-features", default=r"..\backend\IDS_Project\configuration\feature_names.json")
args = ap.parse_args()

SPLIT_BY_DAY = {"Thursday-15-02": "dos_day", "Friday-02-03": "bot_day", "Thursday-22-02": "web_day"}

a = pd.read_csv(os.path.join(args.pkg, "ids2018_aligned_sample.csv.gz"), low_memory=False)
a["day"] = a["source_file"].str.split("_").str[0].str.replace("-2018", "", regex=False)
a = a[a["day"].isin(SPLIT_BY_DAY)].copy()
a["Timestamp"] = pd.to_datetime(a["Timestamp"], errors="coerce")
a = a.dropna(subset=["Timestamp"])
print("Rows with a valid timestamp:", len(a))

feats = [c for c in a.columns if c not in {"Label", "Timestamp", "source_file", "day"}]
a[feats] = a[feats].replace([np.inf, -np.inf], np.nan)
feats = [c for c in feats if a[c].notna().any()]
a[feats] = a[feats].fillna(a[feats].median()).fillna(0)

# coverage check against the features the LIVE model expects
if os.path.isfile(args.live_features):
    live = json.load(open(args.live_features))
    have = set(feats)
    missing = [f for f in live if f.replace(" ", "_") not in have]
    print("\nLive model expects", len(live), "features;", len(missing), "missing from this data:", missing)
else:
    print("\n(Could not find the live feature list, skipping coverage check)")

# keep at most N per (day, class), then restore chronological order
a = pd.concat([g.sample(min(len(g), args.per_class), random_state=42) for _, g in a.groupby(["day", "Label"])])
a = a.sort_values("Timestamp", kind="stable").reset_index(drop=True)

engine = create_engine(args.db)
with engine.begin() as c:
    did = c.execute(text("SELECT dataset_id FROM datasets WHERE name LIKE 'IDS2018%' LIMIT 1")).scalar()
    if did is None:
        c.execute(text("INSERT INTO datasets (name, version, source_url) VALUES "
                       "('IDS2018 (3-day sample)', '2018', 'https://www.unb.ca/cic/datasets/ids-2018.html')"))
        did = c.execute(text("SELECT LAST_INSERT_ID()")).scalar()
    already = c.execute(text("SELECT COUNT(*) FROM flows WHERE dataset_id=:d"), {"d": did}).scalar()
if already:
    raise SystemExit("Dataset %s already has %s flows. Delete them first, then re-run." % (did, already))

out = pd.DataFrame({
    "dataset_id": did,
    "ts": a["Timestamp"].values,
    "features": [json.dumps(r) for r in a[feats].round(4).to_dict("records")],
    "label": a["Label"].values,
    "is_attack": (a["Label"] != "Normal").values,
    "split": a["day"].map(SPLIT_BY_DAY).values,
})
out.to_sql("flows", engine, if_exists="append", index=False, chunksize=2000)
print("\nLoaded", len(out), "flows as dataset", did)
print(out.groupby("split").agg(rows=("label", "size"), start=("ts", "min"), end=("ts", "max")).to_string())
print(out.groupby(["split", "label"]).size().to_string())