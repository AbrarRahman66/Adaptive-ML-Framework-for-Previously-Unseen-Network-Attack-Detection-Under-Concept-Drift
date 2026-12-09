"""
IDS backend: loads the saved models ONCE at startup, predicts, and stores results in Rayan's
MariaDB database `nids` (tables: datasets, experiments, flows, predictions, alerts, drift_events).

Run:   python -m uvicorn main:app --reload
Env:   MODEL_DIR     path to the IDS_Project folder          (default: ./IDS_Project)
       DATABASE_URL  mysql+pymysql://root:@127.0.0.1:3306/nids   (XAMPP default: user root, empty password)
       AUTO_MIGRATE  1 (default) = add the extra nullable columns from nids_migration.sql on startup

Preprocessing (must match training):
  RF + XGBoost : clean -> imputer -> predict            (NOT scaled)
  Autoencoder  : clean -> imputer -> scaler -> reconstruction error
"""
import os, json, math, logging
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import tensorflow as tf
import threading
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from live_features import load_capture_mapping, map_capture_features

log = logging.getLogger("ids")
MODEL_DIR = os.getenv("MODEL_DIR", "IDS_Project")
DATABASE_URL = os.getenv("DATABASE_URL")
AUTO_MIGRATE = os.getenv("AUTO_MIGRATE", "1") == "1"
MAX_MISSING_FRACTION = 0.5
DRIFT_WARMUP = int(os.getenv("DRIFT_WARMUP_FLOWS", "100"))
DRIFT_CONFIRMATION_WINDOW = int(os.getenv("DRIFT_CONFIRMATION_WINDOW", "100"))
DRIFT_COOLDOWN = int(os.getenv("DRIFT_COOLDOWN_FLOWS", "250"))
EXPERIMENT_NAME = "Hybrid RF+XGB+AE"          # value written to experiments.model
LABEL_ATTACK, LABEL_BENIGN, LABEL_UNSEEN = "attack", "benign", "unseen_anomaly"

S = {}                                         # everything loaded at startup


# ------------------------------------------------------------------ helpers
def severity(conf: float) -> str:
    """Same rule as Rayan's existing alerts: >=0.9 high, 0.7-0.89 medium, else low."""
    return "high" if conf >= 0.9 else "medium" if conf >= 0.7 else "low"


def jsonable(v):
    """NaN / inf are not valid JSON (the DB column has CHECK json_valid)."""
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(v) or math.isinf(v)) else v


def to_model_names(d: dict) -> dict:
    """Accept both naming styles: 'Flow Bytess' (model) and 'Flow_Bytess' (database JSON)."""
    out = {}
    for k, v in d.items():
        if k in S["feature_set"]:
            out[k] = v
        elif k in S["alias"]:
            out[S["alias"][k]] = v
    return out


def to_db_names(d: dict) -> dict:
    """Database convention: underscores instead of spaces."""
    return {k.replace(" ", "_"): jsonable(v) for k, v in d.items()}


def db_required():
    if S["engine"] is None:
        raise HTTPException(503, "Database not configured (set DATABASE_URL).")


# ------------------------------------------------------------------ startup
def ensure_experiment(engine) -> int:
    params = {"model_version": S["version"], "threshold_name": S["threshold_name"],
              "threshold": S["threshold"], "n_features": len(S["features"]),
              "trained_on": S["meta"].get("trained_on"), "components": ["RandomForest", "XGBoost", "Autoencoder"]}
    with engine.begin() as c:
        row = c.execute(text(
            "SELECT exp_id FROM experiments WHERE model=:m "
            "AND JSON_UNQUOTE(JSON_EXTRACT(params,'$.model_version'))=:v ORDER BY exp_id DESC LIMIT 1"),
            {"m": EXPERIMENT_NAME, "v": S["version"]}).first()
        if row:
            return int(row[0])
        r = c.execute(text("INSERT INTO experiments (model, params, held_out_attack) VALUES (:m, :p, 'none')"),
                      {"m": EXPERIMENT_NAME, "p": json.dumps(params)})
        return int(r.lastrowid)


@asynccontextmanager
async def lifespan(app: FastAPI):
    p = lambda *a: os.path.join(MODEL_DIR, *a)
    def first_path(*parts):
        for path in parts:
            if os.path.isfile(path):
                return path
        raise FileNotFoundError("Model artifact missing; checked: " + ", ".join(parts))

    rf_path = first_path(p("models", "random_forest.joblib"), p("rf.joblib"))
    xgb_json_path = p("models", "xgboost.json")
    xgb_joblib_path = p("xgb.joblib")
    imputer_path = first_path(p("preprocessing", "imputer.joblib"), p("imputer.joblib"))
    scaler_path = first_path(p("preprocessing", "scaler.joblib"), p("scaler.joblib"))
    ae_path = first_path(p("models", "autoencoder.keras"), p("autoencoder.keras"))
    feature_path = first_path(p("configuration", "feature_names.json"), p("features.json"))
    threshold_path = first_path(p("configuration", "thresholds.json"), p("thresholds.json"))
    metadata_path = first_path(p("configuration", "model_metadata.json"), p("metadata.json"))

    S["rf"] = joblib.load(rf_path)
    if os.path.isfile(xgb_json_path):
        S["xgb"] = xgb.XGBClassifier()
        S["xgb"].load_model(xgb_json_path)
    else:
        S["xgb"] = joblib.load(xgb_joblib_path)
    S["ae"] = tf.keras.models.load_model(ae_path)
    S["imputer"] = joblib.load(imputer_path)
    S["scaler"] = joblib.load(scaler_path)
    S["features"] = json.load(open(feature_path, encoding="utf-8"))
    S["feature_set"] = set(S["features"])
    S["alias"] = {f.replace(" ", "_"): f for f in S["features"]}
    S["capture_mapping"] = load_capture_mapping(MODEL_DIR)

    th = json.load(open(threshold_path, encoding="utf-8"))
    S["thresholds"] = {k: v for k, v in th.items() if k.startswith("threshold_")}
    S["threshold_name"] = th["selected_threshold"]
    S["threshold"] = th[S["threshold_name"]]
    S["meta"] = json.load(open(metadata_path, encoding="utf-8"))
    S["version"] = str(S["meta"]["model_version"])

    try:
        from river.drift import ADWIN, PageHinkley
        S["drift_detectors"] = {
            "ADWIN": ADWIN(delta=0.002),
            "PageHinkley": PageHinkley(
                min_instances=30,
                delta=0.005,
                threshold=5.0,
                alpha=0.9999,
                mode="up",
            ),
        }
    except Exception as e:
        S["drift_detectors"] = {}
        log.warning("River drift detectors unavailable: %s", e)
    S["drift_lock"] = threading.Lock()
    S["n_seen"] = 0
    S["last_drift"] = {}
    S["drift_pending"] = {}
    S["drift_previous"] = {name: False for name in S["drift_detectors"]}
    S["last_confirmed_drift_sample"] = 0

    S["engine"], S["exp_id"] = None, None
    if DATABASE_URL:
        S["engine"] = create_engine(DATABASE_URL, pool_pre_ping=True)
        if AUTO_MIGRATE:
            sql = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nids_migration.sql")).read()
            sql = "\n".join(l for l in sql.splitlines() if not l.strip().startswith("--"))
            with S["engine"].begin() as c:
                for stmt in [s for s in sql.split(";") if s.strip()]:
                    c.execute(text(stmt))
        S["exp_id"] = ensure_experiment(S["engine"])
        try:
            with S["engine"].begin() as c:
                c.execute(text("UPDATE adaptation_events SET decision='deployed' "
                               "WHERE candidate_version=:v AND decision='approved'"),
                          {"v": S["version"]})
        except Exception:
            log.debug("Adaptation history table not available yet", exc_info=True)
    log.info("Models loaded (v%s). DB: %s, exp_id: %s", S["version"], bool(S["engine"]), S["exp_id"])
    yield


app = FastAPI(title="Adaptive NIDS API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Flow(BaseModel):
    features: dict[str, float | None]
    context: dict[str, str | int | float | None] | None = None


class Batch(BaseModel):
    flows: list[Flow]


# ------------------------------------------------------------------ models
def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reindex(columns=S["features"])
    df = df.apply(pd.to_numeric, errors="coerce")
    return df.replace([np.inf, -np.inf], np.nan)


def verdict(rf_pred: int, xgb_pred: int, anomaly: bool) -> str:
    if rf_pred == 1 or xgb_pred == 1:
        return "known_attack"
    if anomaly:
        return "possible_unseen_attack"
    return "normal"


def run_models(rows: list[dict]) -> list[dict]:
    df = clean(pd.DataFrame([to_model_names(r) for r in rows]))
    Xi = pd.DataFrame(S["imputer"].transform(df), columns=S["features"])
    Xs = S["scaler"].transform(Xi)
    rf_pred = S["rf"].predict(Xi);   rf_prob = S["rf"].predict_proba(Xi)[:, 1]
    xg_pred = S["xgb"].predict(Xi);  xg_prob = S["xgb"].predict_proba(Xi)[:, 1]
    err = np.mean((Xs - S["ae"](Xs, training=False).numpy()) ** 2, axis=1)

    thr, out = S["threshold"], []
    for i in range(len(Xi)):
        anomaly = bool(err[i] > thr)
        v = verdict(int(rf_pred[i]), int(xg_pred[i]), anomaly)
        avg_att = float((rf_prob[i] + xg_prob[i]) / 2)
        if v == "known_attack":
            label, conf = LABEL_ATTACK, avg_att
        elif v == "possible_unseen_attack":
            label, conf = LABEL_UNSEEN, float(err[i] / (err[i] + thr))   # 0.5 at the threshold, ->1 as error grows
        else:
            label, conf = LABEL_BENIGN, 1.0 - avg_att
        out.append({
            "rf_pred": int(rf_pred[i]), "rf_prob_attack": float(rf_prob[i]),
            "xgb_pred": int(xg_pred[i]), "xgb_prob_attack": float(xg_prob[i]),
            "recon_error": float(err[i]), "anomaly_flag": anomaly,
            "threshold_name": S["threshold_name"], "threshold": thr,
            "final_verdict": v, "predicted_label": label, "confidence": round(conf, 4),
            "model_version": S["version"],
        })
    return out


# ------------------------------------------------------------------ database writes
def write_prediction(c, flow_id: int, r: dict) -> dict:
    """Insert one row into predictions (+ alerts for attacks / unseen anomalies). Returns the new ids."""
    res = c.execute(text(
        "INSERT INTO predictions (exp_id, flow_id, predicted_label, confidence, rf_pred, rf_prob_attack, "
        "xgb_pred, xgb_prob_attack, recon_error, anomaly_flag, final_verdict, model_version) VALUES "
        "(:e, :f, :l, :c, :rp, :rpp, :xp, :xpp, :re, :a, :v, :mv)"),
        {"e": S["exp_id"], "f": flow_id, "l": r["predicted_label"], "c": r["confidence"],
         "rp": r["rf_pred"], "rpp": r["rf_prob_attack"], "xp": r["xgb_pred"], "xpp": r["xgb_prob_attack"],
         "re": r["recon_error"], "a": int(r["anomaly_flag"]), "v": r["final_verdict"],
         "mv": S["version"]})
    ids = {"flow_id": flow_id, "pred_id": int(res.lastrowid), "alert_id": None}
    if r["final_verdict"] != "normal":
        a = c.execute(text("INSERT INTO alerts (pred_id, severity, status) VALUES (:p, :s, 'new')"),
                      {"p": ids["pred_id"], "s": severity(r["confidence"])})
        ids["alert_id"] = int(a.lastrowid)
    return ids


def update_drift(err: float):
    """Monitor live-flow reconstruction scores and confirm only paired detector alarms."""
    threshold = max(float(S["threshold"]), 1e-12)
    score = float(err / (err + threshold))
    event = None

    with S["drift_lock"]:
        S["n_seen"] += 1
        sample_no = S["n_seen"]
        detectors = S.get("drift_detectors", {})
        for name, detector in detectors.items():
            detector.update(score)
            alarm = bool(detector.drift_detected)
            if alarm and not S["drift_previous"].get(name, False):
                S["drift_pending"][name] = sample_no
            S["drift_previous"][name] = alarm

        S["drift_pending"] = {
            name: seen for name, seen in S["drift_pending"].items()
            if sample_no - seen <= DRIFT_CONFIRMATION_WINDOW
        }
        required = set(detectors)
        warm = sample_no >= DRIFT_WARMUP
        cooled = sample_no - S.get("last_confirmed_drift_sample", 0) >= DRIFT_COOLDOWN
        if required and required.issubset(S["drift_pending"]) and warm and cooled:
            event = {
                "detector": "+".join(sorted(required)),
                "n_samples_seen": sample_no,
                "score": score,
                "model_version": S["version"],
            }
            S["last_drift"]["confirmed"] = event
            S["last_confirmed_drift_sample"] = sample_no
            S["drift_pending"] = {}

    if event and S.get("engine") is not None:
        try:
            with S["engine"].begin() as c:
                c.execute(text("INSERT INTO drift_events (exp_id, detected_at, detector, score) "
                               "VALUES (:e, NOW(), :d, :s)"),
                          {"e": S["exp_id"], "d": event["detector"], "s": event["score"]})
        except Exception:
            log.exception("Failed to write confirmed score-shift event")


def process(flows: list[Flow], store: bool, observe_drift: bool = False) -> list[dict]:
    if store and S.get("engine") is None:
        raise HTTPException(503, "Database storage is unavailable; set DATABASE_URL and start MySQL.")
    for f in flows:
        known = len(to_model_names(f.features))
        if known < len(S["features"]) * (1 - MAX_MISSING_FRACTION):
            raise HTTPException(422, f"Too few recognised features ({known}/{len(S['features'])}). "
                                     "Use the names from GET /features (spaces or underscores both work).")
    results = run_models([f.features for f in flows])
    for f, r in zip(flows, results):
        r["stored"] = False
        if store and S["engine"] is not None:
            try:
                with S["engine"].begin() as c:
                    fid = c.execute(text(
                        "INSERT INTO flows (dataset_id, ts, features, flow_context, label, is_attack, split) "
                        "VALUES (NULL, NOW(), :f, :ctx, NULL, NULL, NULL)"),
                        {"f": json.dumps(to_db_names(f.features)),
                         "ctx": json.dumps(f.context, ensure_ascii=False) if f.context else None}).lastrowid
                    r.update(write_prediction(c, int(fid), r))
                r["stored"] = True
            except Exception as e:
                log.exception("DB write failed for an inference result")
                raise HTTPException(503, "Prediction was computed but could not be stored in MySQL: " + str(e)[:180])
        if observe_drift:
            update_drift(r["recon_error"])
    return results


# ------------------------------------------------------------------ endpoints
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": S.get("version"),
        "n_features": len(S.get("features", [])),
        "threshold": S.get("threshold_name"),
        "database": S.get("engine") is not None,
        "exp_id": S.get("exp_id"),
        "drift_detectors": list(S.get("drift_detectors", {}).keys()),
    }


@app.get("/features")
def features():
    return {"feature_names": S["features"], "thresholds": S["thresholds"], "selected": S["threshold_name"],
            "note": "Names with spaces or underscores are both accepted."}


@app.post("/predict")
def predict(flow: Flow, store: bool = True):
    """Score one model-aligned flow and include it in the live drift stream."""
    return process([flow], store, observe_drift=True)[0]


@app.post("/predict/cicflowmeter")
def predict_cicflowmeter(raw_flow: dict, store: bool = True):
    """Receive one completed flow directly from CICFlowMeter's HTTP output mode."""
    features = map_capture_features(raw_flow, S["features"], S["capture_mapping"])
    if not features:
        raise HTTPException(422, "No model features matched the CICFlowMeter flow.")
    context = {}
    for key in ("src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"):
        value = raw_flow.get(key)
        if value is not None and isinstance(value, (str, int, float)):
            context[key] = value
    flow = Flow(features=features, context=context or None)
    return process([flow], store, observe_drift=True)[0]


@app.post("/predict/batch")
def predict_batch(batch: Batch, store: bool = True, observe_drift: bool = False):
    """Score a batch of CSV/replay rows; drift is opt-in so replays do not affect live drift."""
    if not batch.flows:
        raise HTTPException(422, "No flows supplied.")
    return {"count": len(batch.flows), "results": process(batch.flows, store, observe_drift)}


@app.post("/predict/stored")
def predict_stored(limit: int = Query(200, ge=1, le=2000), split: str | None = Query("test")):
    """Score flows ALREADY in the database that this model has not scored yet.
    Defaults to split='test' because the model was trained on the 'train' flows (use split=all to include them)."""
    db_required()
    where, params = "", {"e": S["exp_id"], "l": limit}
    if split and split != "all":
        where, params["s"] = "AND f.split = :s", split
    with S["engine"].connect() as c:
        rows = c.execute(text(
            "SELECT f.flow_id, f.features, f.is_attack FROM flows f "
            "WHERE f.features IS NOT NULL AND NOT EXISTS "
            "(SELECT 1 FROM predictions p WHERE p.flow_id = f.flow_id AND p.exp_id = :e) "
            f"{where} ORDER BY f.flow_id LIMIT :l"), params).mappings().all()
    if not rows:
        return {"scored": 0, "message": "No unscored flows found for this filter."}
    feats = [json.loads(r["features"]) for r in rows]
    results = run_models(feats)
    counts, agree, labelled = {}, 0, 0
    with S["engine"].begin() as c:
        for row, r in zip(rows, results):
            write_prediction(c, int(row["flow_id"]), r)
            counts[r["final_verdict"]] = counts.get(r["final_verdict"], 0) + 1
            if row["is_attack"] is not None:
                labelled += 1
                agree += int((r["final_verdict"] != "normal") == bool(row["is_attack"]))
    return {"scored": len(results), "verdicts": counts,
            "agreement_with_ground_truth": round(agree / labelled, 4) if labelled else None}


@app.get("/predictions/recent")
def recent(limit: int = Query(50, ge=1, le=500), all_experiments: bool = False):
    db_required()
    cond = "" if all_experiments else "WHERE p.exp_id = :e"
    with S["engine"].connect() as c:
        rows = c.execute(text(
            "SELECT p.pred_id, p.exp_id, p.flow_id, p.predicted_label, p.confidence, p.final_verdict, "
            "p.rf_prob_attack, p.xgb_prob_attack, p.recon_error, p.anomaly_flag, p.created_at, "
            "a.alert_id, a.severity, a.status FROM predictions p "
            f"LEFT JOIN alerts a ON a.pred_id = p.pred_id {cond} ORDER BY p.pred_id DESC LIMIT :l"),
            {"e": S["exp_id"], "l": limit}).mappings().all()
    return [dict(r) for r in rows]


@app.get("/alerts/recent")
def alerts_recent(limit: int = Query(50, ge=1, le=500), status: str | None = None):
    db_required()
    cond = "WHERE a.status = :s" if status else ""
    with S["engine"].connect() as c:
        rows = c.execute(text(
            "SELECT a.alert_id, a.severity, a.status, p.pred_id, p.flow_id, p.predicted_label, "
            "p.confidence, p.final_verdict, p.recon_error FROM alerts a "
            f"JOIN predictions p ON p.pred_id = a.pred_id {cond} ORDER BY a.alert_id DESC LIMIT :l"),
            {"s": status, "l": limit}).mappings().all()
    return [dict(r) for r in rows]


@app.patch("/alerts/{alert_id}")
def alert_update(alert_id: int, status: str = Query(..., pattern="^(new|ack|closed)$")):
    db_required()
    with S["engine"].begin() as c:
        n = c.execute(text("UPDATE alerts SET status=:s WHERE alert_id=:a"), {"s": status, "a": alert_id}).rowcount
    if not n:
        raise HTTPException(404, "Alert not found (or status unchanged).")
    return {"alert_id": alert_id, "status": status}


@app.get("/drift/status")
def drift_status():
    return {
        "detectors": list(S.get("drift_detectors", {}).keys()),
        "n_samples_seen": S.get("n_seen", 0),
        "last_drift": S.get("last_drift", {}),
        "pending_detector_alarms": S.get("drift_pending", {}),
        "warmup_flows": DRIFT_WARMUP,
        "confirmation_window_flows": DRIFT_CONFIRMATION_WINDOW,
        "model_version": S.get("version"),
    }
