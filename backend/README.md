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

## Build the named-class bundle

The repo now includes `backend/IDS_Project/model_versions/multiclass_v3`. To retrain it from the root `IDS2025.csv`, run from the project root:

    .\backend\.venv\Scripts\python.exe training\train_multiclass.py --data IDS2025.csv

This takes several minutes on CPU. It saves a new bundle under `backend/IDS_Project/model_versions`; keep the selected version in `registry/active.json` unchanged until you have reviewed the saved `evaluation.json`. The current default is `multiclass_v3`; `multiclass_v2` is intentionally marked rejected because it was trained before duplicate-row removal. The Models page also lists the original binary `v1` for rollback.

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

## Model choices and limitations

The original `v1` bundle remains the binary RF/XGBoost/autoencoder model. It reports `Attack` or `Normal` and does not name attack families. `training/train_multiclass.py` builds a separate multiclass bundle from the repository's IDS2025 CSV: DoS/DDoS is excluded from classifier training, while Botnet, Brute Force, Infiltration, Normal, PortScan and Web Attack are modeled as named classes. It removes identical feature rows and conflicting duplicate feature vectors before splitting. RF and XGBoost probabilities are averaged for the class decision; a low known-class confidence or high benign-only autoencoder error yields `Unknown/Suspicious`. The Models page can switch between bundles and roll back. `registry/active.json` selects `multiclass_v3` on the next backend launch; the previous binary `v1` remains available.

The current v3 evaluation is a random, de-duplicated, same-dataset split rather than an independent network or cross-dataset test. In the local run, known test macro-F1 was 0.802, 4.80% of known test flows were rejected as Unknown/Suspicious, and 74.11% of held-out DoS/DDoS flows were rejected. Some held-out flows still receive a known-class guess, so unknown detection is not complete. Infiltration had only four test examples and was not detected in this run; that class score is not reliable. Re-evaluate on untouched CSE-CIC-IDS2018 and analyst-reviewed live benign traffic before making broader claims.

An alert is currently created per suspicious flow. It is not a multi-flow incident detector, and one unusual flow should be interpreted as a lead for review rather than proof of an attack campaign. The autoencoder threshold was calibrated on dataset validation traffic; it is not calibrated to a particular 2026 home or campus network. Measure the false-positive rate on a separate analyst-reviewed benign capture before changing the threshold or presenting a local-network accuracy claim.

ADWIN and Page-Hinkley consume a bounded reconstruction-error score on live inference calls only. The code waits for both detectors to alarm within the configured confirmation window, after a 100-flow warm-up, and applies a 250-flow cooldown. This reduces single-detector noise but detects a score-distribution shift, not ground-truth concept drift. Detector state is in memory and resets when the backend restarts. A detected shift is evidence to investigate, not an instruction to deploy a model automatically.

The adaptation is not unsupervised self-training. `training/adapt_multiclass.py`, launched by Review & Adapt, uses only analyst-confirmed rows. An attack review must include a meaningful family; a normal review becomes the `Normal` class. The candidate combines these reviews with a balanced replay of the active bundle's old training rows, holds reviewed rows out for validation, and must retain old-class macro-F1 and normal false-alarm limits while meeting the recall target for every newly added family. Simulated labels are excluded. The candidate is saved and gate-reported, but is never activated automatically; use the Models page to activate it or roll back.

## Local launch notes

1. Start XAMPP MySQL and ensure the `nids` database exists.
2. Edit `scripts/start_all.example.bat`: set `NIDS_INTERFACE` to the adapter name shown by Scapy, and change the database URL if needed.
3. Run that script from an Administrator terminal so Npcap can capture. It launches the API and dashboard bound to `127.0.0.1`; the dashboard prints its generated Basic Auth password when `DASH_PASSWORD` is unset.
4. Sign in at `http://127.0.0.1:8002/`, then press **Start live monitoring**. Confirm the dashboard's live-flow count and prediction table change after flows complete. The dashboard terminal shows CICFlowMeter errors.
5. Press **Stop live monitoring** when finished. Only monitor an interface/network you own or are authorized to monitor.

Static syntax checks were run for the edited Python modules and dashboard JavaScript. Real packet capture, MySQL writes, local benign false-positive calibration, and attack/drift demonstrations still need to be confirmed on the target PC and authorized network.

## Stored-flow review and adaptation inputs

Every successful live prediction with `store=true` writes the numeric feature vector as JSON to `flows.features`; `predictions` stores the output, named class, class-probability JSON and a link through `flow_id`. `backend/nids_migration.sql` adds the class fields to an existing MySQL database. The dashboard's **Review** page shows unreviewed alerts 30 at a time with a Load more control. An analyst can mark a flow attack or normal and add an attack-family name and notes; the review is stored in `review_labels` and the exact feature vector remains linked through `flow_id`.

The Review page can build a class-aware candidate when there are at least 50 analyst-confirmed Normal rows and 50 rows for a new, named family. The simulated analyst is a replay-only demonstration that copies dataset ground truth onto flagged replay flows; it is not an actual analyst and its labels cannot train candidates. Candidate training runs locally using the bundle's replay data; Colab is used for initial notebook experiments, not required for this packaged update. Model activation through the Models page uses the local registry and requires `psutil` in the backend virtual environment (`python -m pip install psutil`).

The **Experiments** page is separate from the live model. Its training action runs `training/train_nodos.py` locally using the selected IDS2025-format dataset, and the selected attack class is now the class actually withheld from training. It writes a result package under `dashboard/runs`; it does not replace or activate the live bundle. The IDS2018 adaptation benchmark requires IDS2018 input files and a `training/models_noDoS` baseline package, and is not the live class-aware adaptation flow.
