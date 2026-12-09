# IDS backend (connected to the `nids` MariaDB database)

## Folder layout
backend/
  main.py  nids_migration.sql  requirements.txt  test_sample.py
  IDS_Project/            <- saved models from Google Drive (without data/)

## 1. Database (XAMPP)
1. Start Apache + MySQL in the XAMPP control panel.
2. phpMyAdmin -> import `nids.sql` (Rayan's file) if the `nids` database is not already there.
3. XAMPP default login is user `root` with an EMPTY password.

## 2. Run
Python 3.13, fresh venv, `python -m pip install -r requirements.txt`, then (PowerShell):

    $env:DATABASE_URL="mysql+pymysql://root:@127.0.0.1:3306/nids"
    python -m uvicorn main:app --reload

If root has a password: mysql+pymysql://root:PASSWORD@127.0.0.1:3306/nids

On startup the backend (a) adds extra NULLABLE columns to `predictions` (see nids_migration.sql; nothing is
removed or changed) and (b) registers this model in `experiments` (model = "Hybrid RF+XGB+AE") and uses its exp_id.

## 3. Test
    python test_sample.py        -> True / True / True   (does not write to the database)

## How it uses Rayan's tables
- flows        : new flows posted to /predict are inserted (features JSON with underscore names, label/split NULL)
- predictions  : predicted_label = attack | benign | unseen_anomaly ; confidence ; plus the new columns
                 rf/xgb probabilities, recon_error, anomaly_flag, final_verdict
- alerts       : created for every attack and unseen_anomaly; severity high>=0.9, medium>=0.7, else low (his rule)
- drift_events : written when ADWIN detects drift in the autoencoder error (score = the error)
- experiments  : one row for this model version

## Endpoints
GET /health, /features, /predictions/recent, /alerts/recent, /drift/status
POST /predict, /predict/batch   (add ?store=false to skip the database)
POST /predict/stored?limit=200&split=test   (scores flows already in the database)
PATCH /alerts/{id}?status=ack|closed

## Current live path and operating behavior

The dashboard **Start live monitoring** button starts the Python CICFlowMeter process through the gateway. CICFlowMeter captures on `NIDS_INTERFACE` and posts each completed bidirectional flow directly to `POST /predict/cicflowmeter`; no CSV file or `tools/live_csv_sender.py` is needed for this path. The CSV sender remains a separate import/replay option. A flow is an aggregate of packets from one conversation, not one packet. CICFlowMeter generally emits a flow when its termination or timeout rules close it, so a fresh empty capture produces no prediction until a flow completes. The former 25-row sender batch size does not affect direct live capture.

The backend loads saved model artifacts from `MODEL_DIR` at startup. Training data is not needed for inference; MySQL is used for persistence and the dashboard's history. Each stored prediction is linked to its flow and experiment and includes the model version. A database write failure now returns HTTP 503 instead of appearing successful. The dashboard refuses to start capture if `/health` says MySQL is unavailable.

`live_features.py` normalizes capture names to the model feature list and, by default, converts Python CICFlowMeter time values from seconds to the training feature unit (microseconds). Set `CICFLOW_TIME_UNIT` to another unit only after checking the installed extractor's version and output. The package's `CWE Flag Count` value is skipped because that implementation does not provide the same semantic field; the fitted imputer supplies its missing value.

## Interpretation and known limitations

The currently configured nested bundle is version `v1` and its metadata says it was trained on IDS2025 only. `training/train_nodos.py` can include CSE-CIC-IDS2018 when its training files are explicitly passed, but that does not change the active bundle until a new run is completed and `MODEL_DIR` is pointed at the saved output. The deployed RF/XGBoost heads are binary attack-versus-benign classifiers. Therefore `attack` means **attack-like traffic detected**, not a specific family such as DDoS or Botnet. The autoencoder flags traffic with reconstruction error above its threshold as `unseen_anomaly` only when the binary classifiers do not already flag it. Because of this binary design, a genuinely novel attack that resembles the learned attack boundary can be labeled `attack`, and this bundle cannot reliably name known attack families. Family-level known-versus-novel decisions require retraining multiclass heads and validating an open-set rule; changing labels in the UI cannot provide that capability.

An alert is currently created per suspicious flow. It is not a multi-flow incident detector, and one unusual flow should be interpreted as a lead for review rather than proof of an attack campaign. The autoencoder threshold was calibrated on dataset validation traffic; it is not calibrated to a particular 2026 home or campus network. Measure the false-positive rate on a separate analyst-reviewed benign capture before changing the threshold or presenting a local-network accuracy claim.

ADWIN and Page-Hinkley consume a bounded reconstruction-error score on live inference calls only. The code waits for both detectors to alarm within the configured confirmation window, after a 100-flow warm-up, and applies a 250-flow cooldown. This reduces single-detector noise but detects a score-distribution shift, not ground-truth concept drift. Detector state is in memory and resets when the backend restarts. A detected shift is evidence to investigate, not an instruction to deploy a model automatically.

`training/adapt_binary.py` is an offline, analyst-reviewed candidate trainer. It uses labeled reviewed rows plus replay data, checks old-class detection retention and new attack/normal validation limits, and writes a candidate bundle only when the gate passes. It does not train itself from unlabeled live traffic, does not add attack-family labels, and does not hot-swap the active model. Deployment is explicit by restarting the API with `MODEL_DIR` set to the candidate directory.

## Local launch notes

1. Start XAMPP MySQL and ensure the `nids` database exists.
2. Edit `scripts/start_all.example.bat`: set `NIDS_INTERFACE` to the adapter name shown by Scapy, and change the database URL if needed.
3. Run that script from an Administrator terminal so Npcap can capture. It launches the API and dashboard bound to `127.0.0.1`; the dashboard prints its generated Basic Auth password when `DASH_PASSWORD` is unset.
4. Sign in at `http://127.0.0.1:8002/`, then press **Start live monitoring**. Confirm the dashboard's live-flow count and prediction table change after flows complete. The dashboard terminal shows CICFlowMeter errors.
5. Press **Stop live monitoring** when finished. Only monitor an interface/network you own or are authorized to monitor.

Static syntax checks were run for the edited Python modules and dashboard JavaScript. Real packet capture, MySQL writes, local benign false-positive calibration, and attack/drift demonstrations still need to be confirmed on the target PC and authorized network.

## Stored-flow review and adaptation inputs

Every successful live prediction with `store=true` writes the numeric feature vector as JSON to `flows.features`; `predictions` stores the model output and references the row through `flow_id`. Thus feature values are expected in the `flows` table, not duplicated into `predictions`. The dashboard's **Review** page reads unreviewed alerts and displays the stored vector for unknown/anomalous flows. An analyst can mark a flow attack or normal and add an attack-family name and notes; these are stored in `review_labels` and the exact feature vector remains linked through `flow_id`.

The Review page can build a candidate after at least 50 analyst-confirmed attack flows and 50 analyst-confirmed normal flows are available. Simulated labels are shown for demonstrations but are excluded from candidate training. The candidate is checked against old-traffic and held-back reviewed-flow gates before it appears on the Models page. This updater remains a binary attack-versus-normal learner; attack-family notes are retained for analysis and do not create a new multiclass class. Model activation through the Models page uses the local registry and requires `psutil` in the backend virtual environment (`python -m pip install psutil`).
