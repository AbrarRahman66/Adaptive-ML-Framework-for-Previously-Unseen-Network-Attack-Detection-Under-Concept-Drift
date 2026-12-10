import base64, csv, json, os, re, secrets, shutil, subprocess, sys, threading, time
from datetime import datetime
from decimal import Decimal

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from sqlalchemy import create_engine, text

DB_URL = os.environ.get("DATABASE_URL", "mysql+pymysql://root:@127.0.0.1:3306/nids")
MODEL_API = os.environ.get("MODEL_API", "http://127.0.0.1:8001")
HERE = os.path.dirname(os.path.abspath(__file__))

engine = create_engine(DB_URL, pool_pre_ping=True)
app = FastAPI()
USER = os.environ.get("DASH_USER", "prof")
PASSWORD = os.environ.get("DASH_PASSWORD") or secrets.token_urlsafe(8)
print("DASHBOARD LOGIN -> user:", USER, "| password:", PASSWORD)


@app.middleware("http")
async def require_login(request: Request, call_next):
    ok = False
    h = request.headers.get("authorization", "")
    if h.lower().startswith("basic "):
        try:
            u, _, p = base64.b64decode(h[6:]).decode().partition(":")
            ok = secrets.compare_digest(u, USER) and secrets.compare_digest(p, PASSWORD)
        except Exception:
            ok = False
    if not ok:
        return Response("Login required", status_code=401,
                        headers={"WWW-Authenticate": 'Basic realm="Eigen Tech NIDS"'})
    return await call_next(request)
sim = {"running": False, "rate": 10, "ticks": 0, "last_error": "", "split": "test"}

sensor_process = None
sensor_error = ""

def sensor_status():
    global sensor_process, sensor_error
    if sensor_process is not None and sensor_process.poll() is not None:
        sensor_error = f"CICFlowMeter stopped (exit code {sensor_process.returncode}). Check the dashboard terminal."
        sensor_process = None
    return {"running": sensor_process is not None, "error": sensor_error}


def sim_loop():
    while True:
        if sim["running"]:
            t0 = time.time()
            try:
                r = requests.post(MODEL_API + "/predict/stored",
                                  params={"limit": sim["rate"], "split": sim["split"]}, timeout=60)
                sim["last_error"] = "" if r.ok else "Model API returned HTTP " + str(r.status_code)
                sim["ticks"] += 1
            except Exception as e:
                sim["last_error"] = "Model API unreachable: " + str(e)[:100]
            time.sleep(max(0.0, 1.0 - (time.time() - t0)))
        else:
            time.sleep(0.2)


threading.Thread(target=sim_loop, daemon=True).start()


def jd(o):
    if isinstance(o, Decimal):
        return float(o)
    if isinstance(o, datetime):
        return o.strftime("%H:%M:%S")
    return str(o)


def rows(c, sql, **p):
    return [dict(r) for r in c.execute(text(sql), p).mappings().all()]


_exp_cache = {"t": 0.0, "v": None}


def active_exp(c):
    now = time.time()
    if now - _exp_cache["t"] > 3:
        _exp_cache["t"] = now
        try:
            v = requests.get(MODEL_API + "/health", timeout=1.5).json().get("exp_id")
            if v:
                _exp_cache["v"] = v
        except Exception:
            pass
    if _exp_cache["v"]:
        return _exp_cache["v"]
    e = c.execute(text("SELECT MAX(exp_id) FROM experiments WHERE model LIKE '%RF+XGB+AE%'")).scalar()
    if e is None:
        e = c.execute(text("SELECT MAX(exp_id) FROM experiments")).scalar()
    return e


def snapshot():
    with engine.connect() as c:
        exp = active_exp(c)
        mix = {r["bucket"]: int(r["n"]) for r in rows(
            c, "SELECT CASE final_verdict WHEN 'normal' THEN 'benign' WHEN 'known_attack' THEN 'attack' "
               "ELSE 'unseen_anomaly' END AS bucket, COUNT(*) AS n FROM predictions "
               "WHERE exp_id=:e GROUP BY bucket", e=exp)}
        open_alerts = c.execute(text(
            "SELECT COUNT(*) FROM alerts a JOIN predictions p ON p.pred_id=a.pred_id "
            "WHERE p.exp_id=:e AND a.status='new'"), {"e": exp}).scalar()
        drift_total = c.execute(text("SELECT COUNT(*) FROM drift_events WHERE exp_id=:e"), {"e": exp}).scalar()
        recent = rows(c, """SELECT p.pred_id, p.flow_id, p.predicted_label, p.predicted_class, p.class_probabilities, p.final_verdict, p.confidence,
                p.rf_prob_attack, p.xgb_prob_attack, p.recon_error, p.anomaly_flag,
                f.label AS true_label, f.ts AS flow_time, a.severity, a.status
            FROM predictions p
            LEFT JOIN flows f ON f.flow_id = p.flow_id
            LEFT JOIN alerts a ON a.pred_id = p.pred_id
            WHERE p.exp_id=:e ORDER BY p.pred_id DESC LIMIT 30""", e=exp)
        alerts = rows(c, """SELECT a.alert_id, a.severity, a.status, p.predicted_label, p.predicted_class, p.class_probabilities, p.final_verdict, p.confidence,
                f.label AS true_label
            FROM alerts a
            JOIN predictions p ON p.pred_id = a.pred_id
            LEFT JOIN flows f ON f.flow_id = p.flow_id
            WHERE p.exp_id=:e AND a.status='new' ORDER BY a.alert_id DESC LIMIT 12""", e=exp)
        drift = rows(c, "SELECT event_id, detected_at, detector, score FROM drift_events "
                        "WHERE exp_id=:e ORDER BY event_id DESC LIMIT 6", e=exp)
        series = rows(c, "SELECT pred_id, recon_error FROM predictions "
                         "WHERE exp_id=:e AND recon_error IS NOT NULL ORDER BY pred_id DESC LIMIT 120", e=exp)
    series.reverse()
    for r in recent:
        r["flow_time"] = str(r["flow_time"]) if r.get("flow_time") else None
    with engine.connect() as c2:
        clock = c2.execute(text("SELECT f.ts FROM predictions p JOIN flows f ON f.flow_id=p.flow_id "
                                "WHERE p.exp_id=:e ORDER BY p.pred_id DESC LIMIT 1"), {"e": exp}).scalar()
    return {"exp": exp,
            "kpi": {"total": sum(mix.values()), "mix": mix, "open_alerts": open_alerts, "drift_total": drift_total, "clock": str(clock) if clock else None},
            "recent": recent, "alerts": alerts, "drift": drift, "series": series}


@app.get("/api/stream")
def stream():
    def gen():
        prev_total, prev_t, rate = None, time.time(), 0.0
        while True:
            try:
                s = snapshot()
                now = time.time()
                if prev_total is not None and now > prev_t:
                    inst = max(0, s["kpi"]["total"] - prev_total) / (now - prev_t)
                    rate = 0.6 * rate + 0.4 * inst
                prev_total, prev_t = s["kpi"]["total"], now
                s["kpi"]["rate"] = round(rate, 1)
                s["sim"] = dict(sim)
                yield "data: " + json.dumps(s, default=jd) + "\n\n"
            except Exception as e:
                yield "data: " + json.dumps({"error": "Database problem: " + str(e)[:150]}) + "\n\n"
            time.sleep(1)
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/sim/start")
def sim_start(rate: int = 10, split: str = "test"):
    if split not in ("test", "dos_day", "bot_day", "web_day"):
        raise HTTPException(400, "unknown replay source")
    sim["rate"] = max(1, min(rate, 200))
    sim["split"] = split
    sim["running"] = True
    return sim


@app.post("/api/sim/stop")
def sim_stop():
    sim["running"] = False
    return sim


@app.post("/api/monitor/start")
def monitor_start():
    global sensor_process, sensor_error
    state = sensor_status()
    if state["running"]:
        return state
    interface = os.environ.get("NIDS_INTERFACE", "").strip()
    if not interface:
        raise HTTPException(503, "Set NIDS_INTERFACE before starting the dashboard.")
    executable = os.environ.get("CICFLOWMETER_BIN") or shutil.which("cicflowmeter")
    if not executable:
        raise HTTPException(503, "cicflowmeter was not found. Start the dashboard using the backend virtual environment.")
    try:
        health = requests.get(MODEL_API.rstrip("/") + "/health", timeout=5)
        health.raise_for_status()
        if not health.json().get("database"):
            raise HTTPException(503, "Model API is reachable but MySQL is unavailable; live results cannot appear on the dashboard.")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(503, "Model API health check failed: " + str(e)[:150])
    endpoint = MODEL_API.rstrip("/") + "/predict/cicflowmeter?store=true"
    try:
        sim["running"] = False
        sensor_process = subprocess.Popen([executable, "-i", interface, "-u", endpoint],
                                          cwd=os.path.dirname(HERE), stdin=subprocess.DEVNULL)
        sensor_error = ""
        return {"running": True, "error": "", "interface": interface}
    except Exception as e:
        sensor_process = None
        sensor_error = str(e)
        raise HTTPException(500, "Could not start CICFlowMeter: " + str(e)[:180])


@app.post("/api/monitor/stop")
def monitor_stop():
    global sensor_process, sensor_error
    if sensor_process is not None:
        try:
            sensor_process.terminate()
            sensor_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            sensor_process.kill()
            sensor_process.wait(timeout=5)
        except Exception as e:
            sensor_error = "Could not stop CICFlowMeter cleanly: " + str(e)[:150]
        sensor_process = None
    return sensor_status()


@app.get("/api/monitor/status")
def monitor_get_status():
    return sensor_status()


@app.patch("/api/alerts/{alert_id}")
def set_alert(alert_id: int, status: str):
    if status not in ("ack", "closed"):
        raise HTTPException(400, "status must be ack or closed")
    with engine.begin() as c:
        c.execute(text("UPDATE alerts SET status=:s WHERE alert_id=:i"), {"s": status, "i": alert_id})
    return {"ok": True}


@app.post("/api/reset")
def reset():
    sim["running"] = False
    with engine.begin() as c:
        e = active_exp(c)
        c.execute(text("DELETE a FROM alerts a JOIN predictions p ON p.pred_id=a.pred_id WHERE p.exp_id=:e"), {"e": e})
        c.execute(text("DELETE FROM drift_events WHERE exp_id=:e"), {"e": e})
        c.execute(text("DELETE FROM predictions WHERE exp_id=:e"), {"e": e})
    return {"ok": True}


@app.get("/")
def home():
    return FileResponse(os.path.join(HERE, "index.html"))	

DB_TABLES = {
    "datasets": "dataset_id", "flows": "flow_id", "experiments": "exp_id",
    "predictions": "pred_id", "drift_events": "event_id", "alerts": "alert_id",
    "review_labels": "review_id",
}
DB_LINKS = {
    "flows": "dataset_id -> datasets",
    "predictions": "exp_id -> experiments, flow_id -> flows",
    "drift_events": "exp_id -> experiments",
    "alerts": "pred_id -> predictions",
    "review_labels": "flow_id -> flows",
}


def jd2(o):
    if isinstance(o, Decimal):
        return float(o)
    if isinstance(o, datetime):
        return o.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(o, (bytes, bytearray)):
        return "<binary>"
    return str(o)


def short(v):
    if isinstance(v, (dict, list)):
        v = json.dumps(v)
    if isinstance(v, str) and len(v) > 90:
        return v[:90] + "..."
    return v


@app.get("/api/db/overview")
def db_overview():
    out = []
    with engine.connect() as c:
        for t, pk in DB_TABLES.items():
            n = c.execute(text("SELECT COUNT(*) FROM " + t)).scalar()
            cols = []
            for r in c.execute(text("SHOW COLUMNS FROM " + t)).fetchall():
                typ = r[1].decode() if isinstance(r[1], bytes) else r[1]
                cols.append({"name": r[0], "type": typ})
            out.append({"table": t, "pk": pk, "rows": n, "columns": cols, "links": DB_LINKS.get(t, "")})
    return Response(json.dumps(out, default=jd2), media_type="application/json")


@app.get("/api/db/table/{name}")
def db_table(name: str, limit: int = 25, offset: int = 0):
    if name not in DB_TABLES:
        raise HTTPException(404, "unknown table")
    limit = max(1, min(limit, 100))
    offset = max(0, offset)
    with engine.connect() as c:
        res = c.execute(text("SELECT * FROM " + name + " ORDER BY " + DB_TABLES[name] +
                             " DESC LIMIT :l OFFSET :o"), {"l": limit, "o": offset})
        cols = list(res.keys())
        data = [[short(v) for v in row] for row in res.fetchall()]
    return Response(json.dumps({"table": name, "columns": cols, "rows": data}, default=jd2),
                    media_type="application/json")


@app.get("/database")
def database_page():
    return FileResponse(os.path.join(HERE, "database.html"))

RUNS_DIR = os.path.join(HERE, "runs")
os.makedirs(RUNS_DIR, exist_ok=True)


@app.get("/api/runs")
def api_runs():
    out = []
    for d in sorted(os.listdir(RUNS_DIR)):
        f = os.path.join(RUNS_DIR, d, "results.json")
        if os.path.isfile(f):
            try:
                with open(f, encoding="utf-8") as fh:
                    r = json.load(fh)
                out.append({"run_id": d, "title": r.get("title", d), "created": r.get("created", ""),
                            "source": r.get("source", "")})
            except Exception:
                pass
    return out


@app.get("/api/runs/{run_id}")
def api_run(run_id: str):
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", run_id):
        raise HTTPException(400, "bad run id")
    f = os.path.join(RUNS_DIR, run_id, "results.json")
    if not os.path.isfile(f):
        raise HTTPException(404, "run not found")
    with open(f, encoding="utf-8") as fh:
        return Response(fh.read(), media_type="application/json")


@app.get("/results")
def results_page():
    return FileResponse(os.path.join(HERE, "results.html"))

def find_train_dir():
    for p in (os.path.join(HERE, "..", "..", "training"), os.path.join(HERE, "..", "training")):
        p = os.path.abspath(p)
        if os.path.isfile(os.path.join(p, "train_nodos.py")):
            return p
    return os.path.abspath(os.path.join(HERE, "..", "..", "training"))


TRAIN_DIR = find_train_dir()
DATA_TRAIN = os.path.join(TRAIN_DIR, "datasets")
if not os.path.isdir(DATA_TRAIN):
    DATA_TRAIN = os.path.abspath(os.path.join(HERE, ".."))
DATA_TEST = os.path.join(TRAIN_DIR, "ids2018")
EXCLUDABLE = ["DoS/DDoS", "PortScan", "Brute Force", "Web Attack", "Botnet", "Infiltration", "Heartbleed"]
job = {"running": False, "run_id": "", "done": False, "error": ""}


def scan(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder) if f.lower().endswith((".csv", ".xlsx")))


def read_report(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            lab = r[next(iter(r))]
            rows.append({"label": lab, "n": int(r["n"]), "known": int(r["known_attack"]), "unseen": int(r["unseen_anomaly"]),
                         "benign": int(r["benign"]), "flagged_pct": float(r["flagged_%"])})
    return rows


def build_results(run_id, run_dir, cfg, log):
    out = os.path.join(run_dir, "models")
    kn = read_report(os.path.join(out, "report_ids2025_test.csv"))
    att = [r for r in kn if r["label"] != "Normal"]
    nor = [r for r in kn if r["label"] == "Normal"]
    tp = sum(r["known"] + r["unseen"] for r in att)
    fn = sum(r["benign"] for r in att)
    fp = sum(r["known"] + r["unseen"] for r in nor)
    tn = sum(r["benign"] for r in nor)
    tot = max(1, tp + fn + fp + tn)
    ex = cfg["exclude"]
    res = {"run_id": run_id, "title": "Train on %s without %s" % (cfg["train"], ex),
           "created": time.strftime("%Y-%m-%d %H:%M"), "source": "Run from the Experiments page",
           "config": {"train": cfg["train"], "excluded": [ex], "models": ["Random Forest", "XGBoost", "Autoencoder"],
                      "test": ["IDS2025 held-out split", "IDS2025 %s (never seen)" % ex] + cfg["tests"]},
           "in_dataset": {"accuracy": (tp + tn) / tot, "attack_precision": tp / max(1, tp + fp),
                          "attack_recall": tp / max(1, tp + fn), "false_alarm_pct": round(fp / max(1, fp + tn) * 100, 1), "by_class": kn},
           "model_card": {"n_test": tot}, "cross": [], "takeaways": []}
    try:
        with open(os.path.join(out, "thresholds.json")) as fh:
            t = json.load(fh)
        res["model_card"]["thresholds"] = {"p95": t["threshold_95"], "p99": t["threshold_99"]}
    except Exception:
        pass
    m = re.search(r"RF flags ([\d.]+)% \| XGBoost flags ([\d.]+)% \| autoencoder flags ([\d.]+)% \| hybrid flags ([\d.]+)%", log)
    n = re.search(r"Held out .*?: (\d+)", log)
    if m:
        res["unseen_in_dataset"] = {"label": ex, "n": int(n.group(1)) if n else 0, "rf_pct": float(m.group(1)),
                                    "xgb_pct": float(m.group(2)), "ae_pct": float(m.group(3)), "hybrid_pct": float(m.group(4))}
        res["takeaways"].append("%s was never seen in training: Random Forest flags %s%%, XGBoost %s%%, autoencoder %s%% of its flows." % (ex, m.group(1), m.group(2), m.group(3)))
    res["takeaways"].insert(0, "Known attacks in the same dataset: %.1f%% accuracy with %.1f%% false alarms (random split, so an upper bound)." % ((tp + tn) / tot * 100, fp / max(1, fp + tn) * 100))
    for fn_ in sorted(os.listdir(out)):
        if fn_.startswith("report_ids2018_") and fn_.endswith(".csv"):
            res["cross"].append({"file": fn_[len("report_ids2018_"):-4], "auroc": None, "by_class": read_report(os.path.join(out, fn_))})
    if res["cross"]:
        res["takeaways"].append("Cross-dataset results (IDS2018) are in section 3. Compare the Normal bars (false alarms) with the attack bars.")
    return res


def run_job(run_id, cmd, run_dir, cfg):
    log_path = os.path.join(run_dir, "log.txt")
    try:
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        with open(log_path, "w", encoding="utf-8") as lf:
            rc = subprocess.call(cmd, cwd=TRAIN_DIR, stdout=lf, stderr=subprocess.STDOUT, env=env)
        if rc != 0:
            job["error"] = "Training script failed (exit code %s). See the log." % rc
        else:
            with open(log_path, encoding="utf-8", errors="replace") as fh:
                log_text = fh.read()
            if cfg.get("kind") == "adapt":
                res = build_adapt_results(run_id, run_dir, cfg)
            else:
                res = build_results(run_id, run_dir, cfg, log_text)
            with open(os.path.join(run_dir, "results.json"), "w", encoding="utf-8") as fh:
                json.dump(res, fh)
    except Exception as e:
        job["error"] = str(e)[:200]
    try:
        if job.get("exp_id"):
            p = {"run_id": run_id, "train": cfg["train"], "tests": cfg["tests"],
                 "status": "failed" if job["error"] else "finished"}
            rp = os.path.join(run_dir, "results.json")
            if os.path.isfile(rp):
                with open(rp, encoding="utf-8") as fh:
                    r = json.load(fh)
                if r.get("in_dataset"):
                    p["accuracy"] = round(r["in_dataset"]["accuracy"], 4)
                    p["false_alarm_pct"] = r["in_dataset"]["false_alarm_pct"]
                    if r.get("unseen_in_dataset"):
                        p["unseen_hybrid_pct"] = r["unseen_in_dataset"]["hybrid_pct"]
                if r.get("adaptation"):
                    p["gate_arm_a"] = r["adaptation"]["arm_a"]["gate"]["decision"]
                    p["gate_arm_b"] = r["adaptation"]["arm_b"]["gate"]["decision"]
                    p["dos_flagged_after"] = r["adaptation"]["arm_b"]["rows"][0]["after"]
            with engine.begin() as c:
                c.execute(text("UPDATE experiments SET params=:p WHERE exp_id=:i"), {"p": json.dumps(p), "i": job["exp_id"]})
    except Exception:
        pass
    job["running"] = False
    job["done"] = True

@app.get("/api/exp/datasets")
def exp_datasets():
    return {"train": scan(DATA_TRAIN), "test": scan(DATA_TEST), "exclude": EXCLUDABLE}


@app.post("/api/exp/start")
def exp_start(cfg: dict):
    if job["running"]:
        raise HTTPException(409, "A run is already in progress")
    train, ex, tests = cfg.get("train"), cfg.get("exclude"), cfg.get("tests") or []
    if train not in scan(DATA_TRAIN) or ex not in EXCLUDABLE or any(t not in scan(DATA_TEST) for t in tests):
        raise HTTPException(400, "Unknown dataset or class")
    run_id = "run_" + time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RUNS_DIR, run_id)
    os.makedirs(run_dir)
    cmd = [sys.executable, "-u", os.path.join(TRAIN_DIR, "train_nodos.py"), "--ids2025", os.path.join(DATA_TRAIN, train),
           "--exclude", ex, "--out", os.path.join(run_dir, "models")]
    if tests:
        cmd += ["--ids2018"] + [os.path.join(DATA_TEST, t) for t in tests]
        params = {"run_id": run_id, "train": train, "tests": tests, "status": "running"}
    job["exp_id"] = None
    try:
        with engine.begin() as c:
            c.execute(text("INSERT INTO experiments (model, params, held_out_attack) VALUES ('Experiment RF+XGB+AE', :p, :h)"),
                      {"p": json.dumps(params), "h": ex})
            job["exp_id"] = c.execute(text("SELECT LAST_INSERT_ID()")).scalar()
    except Exception:
        job["exp_id"] = None
    job.update(running=True, run_id=run_id, done=False, error="")
    threading.Thread(target=run_job, args=(run_id, cmd, run_dir, {"train": train, "exclude": ex, "tests": tests}), daemon=True).start()
    return {"run_id": run_id}


@app.get("/api/exp/status")
def exp_status():
    tail = ""
    if job["run_id"]:
        p = os.path.join(RUNS_DIR, job["run_id"], "log.txt")
        if os.path.isfile(p):
            with open(p, encoding="utf-8", errors="replace") as fh:
                tail = fh.read()[-6000:]
    return {**job, "log": tail}


@app.get("/experiments")
def experiments_page():
    return FileResponse(os.path.join(HERE, "experiments.html"))

def register_exp(model, params, held):
    try:
        with engine.begin() as c:
            c.execute(text("INSERT INTO experiments (model, params, held_out_attack) VALUES (:m, :p, :h)"),
                      {"m": model, "p": json.dumps(params), "h": held})
            return c.execute(text("SELECT LAST_INSERT_ID()")).scalar()
    except Exception:
        return None


def build_adapt_results(run_id, run_dir, cfg):
    with open(os.path.join(run_dir, "adaptation_results.json"), encoding="utf-8") as fh:
        ar = json.load(fh)
    A, B = ar["arms"]
    st = ar["settings"]

    def rows(arm, spec):
        out = []
        for name, key, field in spec:
            r = arm["results"][key]
            b, a = r["before"][field], r["after"][field]
            if b is not None and a is not None:
                out.append({"name": name, "before": round(b, 1), "after": round(a, 1)})
        return out

    old = [("Old attack classes flagged (IDS2025 test)", "old_test", "attack"),
           ("Old normal flagged (IDS2025 test)", "old_test", "normal")]
    arm_a = {"title": "Arm A: adapt on confirmed IDS2025 DoS flows (%d), test transfer to IDS2018" % A["n_confirmed"],
             "gate": A["gate"],
             "rows": rows(A, [("IDS2025 DoS test flagged", "target_test", "attack"),
                              ("IDS2018 DoS day: DoS flagged", "transfer", "attack"),
                              ("IDS2018 DoS day: normal flagged (false alarms)", "transfer", "normal")] + old)}
    arm_b = {"title": "Arm B: analyst confirms %d early IDS2018 flows, test on the later period" % B["n_confirmed"],
             "gate": B["gate"],
             "rows": rows(B, [("Later period: DoS flagged (IDS2018)", "target_test", "attack"),
                              ("Later period: normal flagged (false alarms)", "target_test", "normal")] + old)}
    bb, ba = B["results"]["target_test"]["before"], B["results"]["target_test"]["after"]
    a_t = A["results"]["transfer"]
    take = [
        "With %d reviewed flows from the new environment, DoS flagged on the later period of the IDS2018 DoS day moves from %.1f%% to %.1f%% (false alarms %.1f%% to %.1f%%); the gate decision was: %s."
        % (st["confirm"], bb["attack"], ba["attack"], bb["normal"], ba["normal"], B["gate"]["decision"].upper()),
        "Adapting on IDS2025 DoS flows alone moves IDS2018 DoS detection from %.1f%% to %.1f%%; the gate decision was: %s."
        % (a_t["before"]["attack"], a_t["after"]["attack"], A["gate"]["decision"].upper()),
        "Limits: the analyst is simulated, the reviewed flows come from the same campaign as the test period, the autoencoder is not adapted, and the gate limits (%.1f / %.1f / %.1f pts, minimum gain %.1f) are placeholders."
        % (st["tol_fa"], st["tol_recall"], st["tol_net_fa"], st["min_gain"]),
    ]
    return {"run_id": run_id, "title": "Adaptation run: %d reviewed flows, IDS2018 DoS day" % st["confirm"],
            "created": time.strftime("%Y-%m-%d %H:%M"), "source": "Run from the Experiments page",
            "config": {"train": cfg["train"], "excluded": ["DoS/DDoS"],
                       "models": ["Random Forest + XGBoost adapted", "Autoencoder unchanged"],
                       "test": ["IDS2025 held-out split", "IDS2018 DoS day, later period"]},
            "takeaways": take,
            "adaptation": {"sub": "IDS2018 Thursday 15 Feb (DoS day). Classifiers retrained on confirmed flows plus a replay of old data; autoencoder unchanged. Reference: a model trained with DoS flags %.1f%% of DoS and %.1f%% of normal flows on this day."
                           % (ar["reference"]["attack"], ar["reference"]["normal"]),
                           "baseline": {"dos": round(bb["attack"], 1), "normal": round(bb["normal"], 1)},
                           "curve": [{"confirmed": st["confirm"], "dos": round(ba["attack"], 1), "normal": round(ba["normal"], 1), "gate": B["gate"]["decision"], "net": B["gate"]["checks"][2]["value"]}],
                           "arm_a": arm_a, "arm_b": arm_b}}


@app.post("/api/exp/adapt")
def exp_adapt(cfg: dict):
    if job["running"]:
        raise HTTPException(409, "A run is already in progress")
    train = cfg.get("train")
    if train not in scan(DATA_TRAIN):
        raise HTTPException(400, "Unknown training dataset")
    try:
        confirm = int(cfg.get("confirm", 500))
        tol_fa, tol_recall = float(cfg.get("tol_fa", 1)), float(cfg.get("tol_recall", 1))
        min_gain, tol_net = float(cfg.get("min_gain", 5)), float(cfg.get("tol_net_fa", 1))
    except Exception:
        raise HTTPException(400, "Numbers expected")
    if not (20 <= confirm <= 2000) or not all(0 <= v <= 100 for v in (tol_fa, tol_recall, min_gain, tol_net)):
        raise HTTPException(400, "Value out of range")
    pkg = os.path.join(TRAIN_DIR, "models_noDoS")
    if not os.path.isfile(os.path.join(pkg, "ids2018_aligned_sample.csv.gz")):
        raise HTTPException(400, "Baseline package models_noDoS not found. Run the baseline experiment first.")
    run_id = "adapt_" + time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RUNS_DIR, run_id)
    os.makedirs(run_dir)
    cmd = [sys.executable, "-u", os.path.join(TRAIN_DIR, "adapt_experiment.py"), "--ids2025", os.path.join(DATA_TRAIN, train),
           "--pkg", "models_noDoS", "--out", run_dir, "--confirm", str(confirm), "--tol-fa", str(tol_fa),
           "--tol-recall", str(tol_recall), "--min-gain", str(min_gain), "--tol-net-fa", str(tol_net)]
    job["exp_id"] = register_exp("Adaptation (gated update)", {"run_id": run_id, "train": train, "confirm": confirm, "status": "running"}, "DoS/DDoS")
    job.update(running=True, run_id=run_id, done=False, error="")
    threading.Thread(target=run_job, args=(run_id, cmd, run_dir, {"kind": "adapt", "train": train, "tests": ["IDS2018 Thursday-15-02"]}), daemon=True).start()
    return {"run_id": run_id}

try:
    import psutil
except ImportError:
    psutil = None

def _find_backend():
    for p in (os.path.join(HERE, ".."), os.path.join(HERE, "..", "backend")):
        p = os.path.abspath(p)
        if os.path.isfile(os.path.join(p, "main.py")):
            return p
    return os.path.abspath(os.path.join(HERE, ".."))


BACKEND_DIR = _find_backend()
REGISTRY = os.environ.get("REGISTRY_DIR") or os.path.abspath(os.path.join(BACKEND_DIR, "..", "registry"))
ORIGINAL_BUNDLE = os.path.join(BACKEND_DIR, "IDS_Project")
ACTIVE_FILE = os.path.join(REGISTRY, "active.json")
swap = {"busy": False, "target": "", "message": "", "error": "", "started": 0.0}
REQUIRED = [("models", "random_forest.joblib"), ("models", "xgboost.json"), ("models", "autoencoder.keras"),
            ("preprocessing", "imputer.joblib"), ("preprocessing", "scaler.joblib"),
            ("configuration", "feature_names.json"), ("configuration", "thresholds.json"),
            ("configuration", "model_metadata.json")]


def read_json(p, default=None):
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


def bundle_ok(d):
    meta = read_json(os.path.join(d, "metadata.json"), {}) or read_json(os.path.join(d, "configuration", "model_metadata.json"), {}) or {}
    if meta.get("task") == "multiclass_open_set":
        required = ["rf_pipeline.joblib", "xgb_model.json", "xgb_label_encoder.joblib",
                    "autoencoder.keras", "autoencoder_preprocessing.joblib", "metadata.json"]
        return all(os.path.isfile(os.path.join(d, name)) for name in required)
    return all(os.path.isfile(os.path.join(d, *r)) for r in REQUIRED)


def scan_bundles():
    out, cands = {}, []
    if os.path.isdir(REGISTRY):
        cands += [os.path.join(REGISTRY, n) for n in sorted(os.listdir(REGISTRY))]
    cands.append(ORIGINAL_BUNDLE)
    multi_root = os.path.join(ORIGINAL_BUNDLE, "model_versions")
    if os.path.isdir(multi_root):
        cands += [os.path.join(multi_root, n) for n in sorted(os.listdir(multi_root))]
    for d in cands:
        if not os.path.isdir(d) or not bundle_ok(d):
            continue
        meta = read_json(os.path.join(d, "configuration", "model_metadata.json"), {}) or read_json(os.path.join(d, "metadata.json"), {})
        info = read_json(os.path.join(d, "registry_info.json"), {})
        v = meta.get("model_version")
        if not v:
            continue
        feats = read_json(os.path.join(d, "configuration", "feature_names.json"), None) or meta.get("features", [])
        th = read_json(os.path.join(d, "configuration", "thresholds.json"), {})
        out[v] = {"version": v, "path": d, "created": info.get("created") or meta.get("built") or "",
                  "gate": info.get("gate", meta.get("gate", "")), "notes": info.get("notes") or meta.get("notes") or "",
                  "trained_on": meta.get("trained_on", ""), "n_features": len(feats),
                  "task": meta.get("task", "binary"), "classes": meta.get("known_classes", list(meta.get("class_names", {}).values())),
                  "threshold": th.get(th.get("selected_threshold", ""), meta.get("unknown_threshold", meta.get("rf_unknown_threshold"))),
                  "original": os.path.abspath(d) == os.path.abspath(ORIGINAL_BUNDLE)}
    return out


def model_health():
    try:
        r = requests.get(MODEL_API + "/health", timeout=2)
        return r.json() if r.ok else None
    except Exception:
        return None


def stop_backend():
    if psutil is None:
        raise RuntimeError("Model activation needs psutil. Install it with: python -m pip install psutil")
    ps = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        cl = " ".join(p.info["cmdline"] or [])
        if "uvicorn" in cl and "main:app" in cl:
            ps.append(p)
    for p in ps:
        try:
            for ch in p.children(recursive=True):
                ch.terminate()
            p.terminate()
        except psutil.Error:
            pass
    gone, alive = psutil.wait_procs(ps, timeout=10)
    for p in alive:
        try:
            p.kill()
        except psutil.Error:
            pass
    time.sleep(2)


def start_backend(bundle_dir):
    env = dict(os.environ, MODEL_DIR=bundle_dir, DATABASE_URL=DB_URL, PYTHONUNBUFFERED="1")
    subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--port", "8001"], cwd=BACKEND_DIR, env=env,
                     creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))


def wait_for(version, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = model_health()
        if h and h.get("model_version") == version and h.get("database"):
            return True
        time.sleep(2)
    return False


def do_switch(target, bundles, previous):
    swap.update(busy=True, target=target, error="", started=time.time(), message="Stopping the current model service...")
    sim["running"] = False
    try:
        global sensor_process, sensor_error
        if sensor_process is not None:
            try:
                sensor_process.terminate()
                sensor_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                sensor_process.kill()
                sensor_process.wait(timeout=5)
            sensor_process = None
            sensor_error = "Live capture stopped during model switch. Press Start live monitoring after activation completes."
        stop_backend()
        swap["message"] = "Starting the new model service (loading takes about a minute)..."
        start_backend(bundles[target]["path"])
        if wait_for(target):
            os.makedirs(REGISTRY, exist_ok=True)
            with open(ACTIVE_FILE, "w", encoding="utf-8") as fh:
                json.dump({"version": target, "previous": previous, "since": time.strftime("%Y-%m-%d %H:%M:%S")}, fh)
            swap["message"] = "Done: %s is live. Press Start stream on the monitor." % target
        else:
            swap["message"] = "The new model service did not come up. Restoring the previous model..."
            stop_backend()
            if previous in bundles:
                start_backend(bundles[previous]["path"])
                wait_for(previous)
            swap["error"] = "Activation of %s failed; the previous model (%s) was restored. Check the bundle." % (target, previous)
    except Exception as e:
        swap["error"] = "Switch failed: " + str(e)[:150]
    swap["busy"] = False


@app.get("/api/models")
def models_state():
    bundles = scan_bundles()
    h = model_health()
    active = h.get("model_version") if h else None
    st = read_json(ACTIVE_FILE, {})
    versions = []
    for v, b in bundles.items():
        b = {k: x for k, x in b.items() if k != "path"}
        b["active"] = (v == active)
        versions.append(b)
    versions.sort(key=lambda x: x["created"] or "")
    try:
        with engine.connect() as c:
            compare = rows(c, """SELECT JSON_UNQUOTE(JSON_EXTRACT(e.params,'$.model_version')) AS version, p.exp_id,
                    f.label AS cls, COUNT(*) AS flows, ROUND(100*AVG(p.final_verdict <> 'normal'),1) AS flagged
                FROM predictions p JOIN flows f ON f.flow_id = p.flow_id JOIN experiments e ON e.exp_id = p.exp_id
                WHERE f.split = 'dos_day' AND f.ts >= '2018-02-15 09:39:30' AND e.model LIKE '%RF+XGB+AE%'
                GROUP BY p.exp_id, version, f.label ORDER BY p.exp_id, f.label""")
    except Exception:
        compare = []
    return {"active": active, "health": h, "previous": st.get("previous"), "since": st.get("since"),
            "swap": dict(swap, elapsed=round(time.time() - swap["started"]) if swap["busy"] else 0),
            "versions": versions, "compare": compare}


@app.post("/api/models/activate")
def models_activate(version: str):
    bundles = scan_bundles()
    if version not in bundles:
        raise HTTPException(404, "Unknown version")
    if swap["busy"] or job["running"]:
        raise HTTPException(409, "Another operation is running")
    if bundles[version]["gate"] == "reject":
        raise HTTPException(400, "This candidate was rejected by the promotion gate and cannot be activated")
    previous = (model_health() or {}).get("model_version")
    if previous == version:
        return {"ok": True, "message": "Already active"}
    threading.Thread(target=do_switch, args=(version, bundles, previous), daemon=True).start()
    return {"ok": True}


@app.get("/models")
def models_page():
    return FileResponse(os.path.join(HERE, "models.html"))

# ======================= Review, candidate building, drift guidance =======================
import random

REVIEW_MIN_PER_CLASS = 50
REVIEW_MIN_TOTAL = 100


def ensure_review_table():
    try:
        with engine.begin() as c:
            c.execute(text("""CREATE TABLE IF NOT EXISTS review_labels (
                review_id BIGINT AUTO_INCREMENT PRIMARY KEY,
                flow_id BIGINT NOT NULL,
                label ENUM('attack','normal') NOT NULL,
                attack_family VARCHAR(80) NULL,
                analyst_notes TEXT NULL,
                source ENUM('analyst','simulated') NOT NULL DEFAULT 'analyst',
                pred_id BIGINT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE KEY uq_flow (flow_id),
                CONSTRAINT fk_review_flow FOREIGN KEY (flow_id) REFERENCES flows(flow_id) ON DELETE CASCADE
            )"""))
        with engine.begin() as c:
            c.execute(text("ALTER TABLE review_labels ADD COLUMN IF NOT EXISTS attack_family VARCHAR(80) NULL"))
            c.execute(text("ALTER TABLE review_labels ADD COLUMN IF NOT EXISTS analyst_notes TEXT NULL"))
    except Exception as e:
        print("review_labels table not created or upgraded:", e)


ensure_review_table()


def review_counts(c):
    out = {"attack": 0, "normal": 0, "simulated": 0, "total": 0,
           "analyst_attack": 0, "analyst_normal": 0,
           "min_per_class": REVIEW_MIN_PER_CLASS, "min_total": REVIEW_MIN_TOTAL}
    for r in rows(c, "SELECT label, source, COUNT(*) AS n FROM review_labels GROUP BY label, source"):
        n = int(r["n"])
        out[r["label"]] += n
        out["total"] += n
        if r["source"] == "simulated":
            out["simulated"] += n
        else:
            out["analyst_" + r["label"]] += n
    out["analyst_families"] = rows(c, "SELECT attack_family AS family, COUNT(*) AS n FROM review_labels "
                                    "WHERE source='analyst' AND label='attack' AND attack_family IS NOT NULL "
                                    "GROUP BY attack_family ORDER BY n DESC")
    return out


def _family_key(value):
    raw = str(value or "").strip().lower()
    compact = re.sub(r"[^a-z0-9]+", "", raw)
    if compact in {"dos", "ddos", "dosddos"}: return "dosddos"
    if compact in {"normal", "benign"}: return "normal"
    if compact in {"portscan"}: return "portscan"
    if compact in {"bruteforce", "sshpatator", "ftpPatator".lower()}: return "bruteforce"
    if compact in {"webattack", "xss", "sqlinjection"}: return "webattack"
    if compact in {"bot", "botnet"}: return "botnet"
    if compact in {"infiltration"}: return "infiltration"
    return compact


_snapshot_base = snapshot


def snapshot():
    s = _snapshot_base()
    s["monitor"] = sensor_status()
    try:
        with engine.connect() as c:
            exp = s.get("exp")
            live_total = c.execute(text("SELECT COUNT(*) FROM predictions p JOIN flows f ON f.flow_id=p.flow_id "
                                        "WHERE p.exp_id=:e AND f.dataset_id IS NULL AND f.label IS NULL"), {"e": exp}).scalar() or 0
            s["live"] = {"total": int(live_total), "recent": rows(c,
                "SELECT p.pred_id, p.flow_id, p.predicted_label, p.predicted_class, p.class_probabilities, p.final_verdict, p.confidence, p.model_version, f.ts "
                "FROM predictions p JOIN flows f ON f.flow_id=p.flow_id "
                "WHERE p.exp_id=:e AND f.dataset_id IS NULL AND f.label IS NULL "
                "ORDER BY p.pred_id DESC LIMIT 20", e=exp)}
            s["adaptations"] = rows(c, "SELECT event_id, old_version, candidate_version, decision, metrics, created_at "
                                        "FROM adaptation_events ORDER BY event_id DESC LIMIT 10")
            for a in s.get("alerts", []):
                row = c.execute(text("SELECT p.flow_id FROM predictions p JOIN alerts a ON a.pred_id=p.pred_id "
                                     "WHERE a.alert_id=:a"), {"a": a["alert_id"]}).first()
                a["flow_id"] = row[0] if row else None
    except Exception:
        s.setdefault("live", {"total": 0, "recent": []})
        s.setdefault("adaptations", [])
    try:
        with engine.connect() as c:
            s["review"] = review_counts(c)
            ids = [int(a["alert_id"]) for a in s["alerts"]]
            if ids:
                m = {r["alert_id"]: r["flow_id"] for r in rows(
                    c, "SELECT a.alert_id, p.flow_id FROM alerts a JOIN predictions p ON p.pred_id=a.pred_id "
                       "WHERE a.alert_id IN (" + ",".join(str(i) for i in ids) + ")")}
                for a in s["alerts"]:
                    a["flow_id"] = m.get(a["alert_id"])
    except Exception:
        s["review"] = {"attack": 0, "normal": 0, "simulated": 0, "total": 0,
                       "min_per_class": REVIEW_MIN_PER_CLASS, "min_total": REVIEW_MIN_TOTAL}
    return s


_scan_bundles_base = scan_bundles


def scan_bundles():
    out = _scan_bundles_base()
    for b in out.values():
        b["report"] = read_json(os.path.join(b["path"], "gate_report.json"))
    return out


@app.get("/api/review/summary")
def review_summary():
    with engine.connect() as c:
        s = review_counts(c)
        exp = active_exp(c)
        s["drift_total"] = c.execute(text("SELECT COUNT(*) FROM drift_events WHERE exp_id=:e"), {"e": exp}).scalar()
    s["model"] = (model_health() or {}).get("model_version")
    return s


@app.get("/api/review/queue")
def review_queue(limit: int = 30, offset: int = 0, unknown_only: bool = True):
    limit = max(1, min(int(limit), 100))
    offset = max(0, int(offset))
    with engine.connect() as c:
        exp = active_exp(c)
        return rows(c, """SELECT a.alert_id, p.flow_id, f.ts AS flow_time, p.predicted_label, p.predicted_class, p.class_probabilities, p.final_verdict, p.confidence,
                p.recon_error, a.severity, f.label AS dataset_label, f.features, f.flow_context
            FROM alerts a JOIN predictions p ON p.pred_id = a.pred_id JOIN flows f ON f.flow_id = p.flow_id
            LEFT JOIN review_labels r ON r.flow_id = f.flow_id
            WHERE p.exp_id=:e AND a.status='new' AND r.flow_id IS NULL
              AND (:unknown_only=0 OR p.final_verdict='possible_unseen_attack')
            ORDER BY a.alert_id DESC LIMIT :l OFFSET :o""", e=exp, l=limit, o=offset, unknown_only=int(unknown_only))


@app.post("/api/review")
def review_set(cfg: dict):
    try:
        fid = int(cfg.get("flow_id"))
    except Exception:
        raise HTTPException(400, "flow_id expected")
    lab = cfg.get("label")
    if lab not in ("attack", "normal"):
        raise HTTPException(400, "label must be attack or normal")
    aid = cfg.get("alert_id")
    with engine.begin() as c:
        if not c.execute(text("SELECT 1 FROM flows WHERE flow_id=:f"), {"f": fid}).first():
            raise HTTPException(404, "Flow not found")
        pid = None
        if aid:
            pid = c.execute(text("SELECT pred_id FROM alerts WHERE alert_id=:a AND pred_id IN "
                                 "(SELECT pred_id FROM predictions WHERE flow_id=:f)"),
                            {"a": int(aid), "f": fid}).scalar()
            if pid is None:
                raise HTTPException(400, "The alert does not belong to this flow.")
        family = (cfg.get("attack_family") or "").strip() or None
        notes = (cfg.get("notes") or "").strip() or None
        if family and len(family) > 80:
            raise HTTPException(400, "attack_family must be 80 characters or fewer.")
        if notes and len(notes) > 5000:
            raise HTTPException(400, "notes must be 5000 characters or fewer.")
        c.execute(text("INSERT INTO review_labels (flow_id, label, attack_family, analyst_notes, source, pred_id) "
                       "VALUES (:f, :l, :family, :notes, 'analyst', :p) "
                       "ON DUPLICATE KEY UPDATE label=VALUES(label), attack_family=VALUES(attack_family), "
                       "analyst_notes=VALUES(analyst_notes), source='analyst', pred_id=VALUES(pred_id)"),
                  {"f": fid, "l": lab, "family": family if lab == "attack" else None, "notes": notes, "p": pid})
        if aid:
            c.execute(text("UPDATE alerts SET status=:s WHERE alert_id=:a"),
                      {"s": "ack" if lab == "attack" else "closed", "a": int(aid)})
    return {"ok": True}


@app.post("/api/review/simulate")
def review_simulate(n: int = 500, window: float = 0.3):
    n = max(20, min(int(n), 4000))
    window = max(0.05, min(float(window), 1.0))
    with engine.begin() as c:
        exp = active_exp(c)
        cand = rows(c, """SELECT f.flow_id, f.label, p.pred_id
            FROM predictions p JOIN flows f ON f.flow_id = p.flow_id
            JOIN alerts a ON a.pred_id=p.pred_id
            WHERE p.exp_id=:e AND f.label IS NOT NULL AND p.final_verdict <> 'normal'
              AND NOT EXISTS (SELECT 1 FROM review_labels r WHERE r.flow_id = f.flow_id)
            ORDER BY f.ts, f.flow_id""", e=exp)
        atk_pos = [i for i, r in enumerate(cand) if r["label"] != "Normal"]
        if len(atk_pos) < 5:
            raise HTTPException(400, "Not enough scored attack flows yet. Stream the replay first.")
        cut = atk_pos[min(len(atk_pos) - 1, max(1, int(len(atk_pos) * window)))]
        pool = cand[:cut + 1]
        atk = [r for r in pool if r["label"] != "Normal"]
        nor = [r for r in pool if r["label"] == "Normal"]
        rnd = random.Random(42)
        pa = rnd.sample(atk, min(n // 2, len(atk)))
        pn = rnd.sample(nor, min(n // 2, len(nor)))
        recs = [{"f": r["flow_id"], "l": "attack" if r["label"] != "Normal" else "normal", "p": r["pred_id"]} for r in pa + pn]
        if recs:
            c.execute(text("INSERT INTO review_labels (flow_id, label, source, pred_id) VALUES (:f, :l, 'simulated', :p) "
                           "ON DUPLICATE KEY UPDATE label=VALUES(label), source=VALUES(source), pred_id=VALUES(pred_id)"), recs)
    return {"added_attack": len(pa), "added_normal": len(pn), "pool_attack": len(atk), "pool_normal": len(nor),
            "source": "simulated", "note": "Uses dataset ground-truth labels for replay alerts; never used for candidate training."}


@app.post("/api/review/clear")
def review_clear():
    with engine.begin() as c:
        c.execute(text("DELETE FROM review_labels WHERE source='simulated'"))
    return {"ok": True, "cleared": "simulated only"}


def run_cand_job(cmd, run_dir):
    try:
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        with open(os.path.join(run_dir, "log.txt"), "w", encoding="utf-8") as lf:
            rc = subprocess.call(cmd, cwd=TRAIN_DIR, stdout=lf, stderr=subprocess.STDOUT, env=env)
        if rc != 0:
            job["error"] = "Candidate build failed (exit code %s). See the log." % rc
    except Exception as e:
        job["error"] = str(e)[:200]
    job["running"] = False
    job["done"] = True


@app.post("/api/review/build")
def review_build(cfg: dict):
    if job["running"] or swap["busy"]:
        raise HTTPException(409, "Another operation is running")
    health = model_health() or {}
    version_now = health.get("model_version")
    bundles = scan_bundles()
    active = bundles.get(version_now)
    if not active or active.get("task") != "multiclass_open_set":
        raise HTTPException(400, "Activate a multiclass_open_set model with replay and validation files before building a class-adaptation candidate.")
    try:
        tol_fa = float(cfg.get("max_normal_fpr_rise", 1)) / 100.0
        tol_recall = float(cfg.get("max_old_f1_drop", 2)) / 100.0
        min_gain = float(cfg.get("min_new_recall", 80)) / 100.0
        min_per_class = int(cfg.get("min_per_class", REVIEW_MIN_PER_CLASS))
    except Exception:
        raise HTTPException(400, "Numbers expected")
    if min_per_class < 10 or min_per_class > 10000 or not all(0 <= v <= 1 for v in (tol_fa, tol_recall, min_gain)):
        raise HTTPException(400, "Value out of range")
    with engine.connect() as c:
        rc_ = review_counts(c)
    families = {str(r["family"]): int(r["n"]) for r in rc_.get("analyst_families", [])}
    base_family_keys = {_family_key(name) for name in active.get("classes", [])}
    generic = {"", "attack", "threat", "unknown", "unknownsuspicious", "suspicious"}
    new_families = {name: count for name, count in families.items()
                    if _family_key(name) not in base_family_keys and _family_key(name) not in generic}
    ready = {name: count for name, count in new_families.items() if count >= min_per_class}
    if rc_["analyst_normal"] < min_per_class or not ready:
        raise HTTPException(400, "Need at least %d analyst-confirmed Normal flows and %d analyst-confirmed flows for one new attack family. Current Normal=%d; family counts=%s. Simulated labels are excluded."
                            % (min_per_class, min_per_class, rc_["analyst_normal"], families))
    sim["running"] = False
    run_id = "cand_" + time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RUNS_DIR, run_id)
    os.makedirs(run_dir)
    version = "multi_rev_" + time.strftime("%y%m%d_%H%M%S")
    cmd = [sys.executable, "-u", os.path.join(TRAIN_DIR, "adapt_multiclass.py"), "--bundle", active["path"],
           "--db", DB_URL, "--registry", REGISTRY, "--version", version,
           "--max-old-f1-drop", str(tol_recall), "--max-normal-fpr-rise", str(tol_fa),
           "--min-new-recall", str(min_gain), "--min-per-class", str(min_per_class)]
    job.update(running=True, run_id=run_id, done=False, error="", exp_id=None)
    threading.Thread(target=run_cand_job, args=(cmd, run_dir), daemon=True).start()
    return {"run_id": run_id, "version": version}


@app.get("/api/models/compare")
def models_compare():
    with engine.connect() as c:
        return rows(c, """SELECT JSON_UNQUOTE(JSON_EXTRACT(e.params,'$.model_version')) AS version, p.exp_id,
                f.label AS cls, COUNT(*) AS flows, ROUND(100*AVG(p.final_verdict <> 'normal'),1) AS flagged
            FROM predictions p JOIN flows f ON f.flow_id = p.flow_id JOIN experiments e ON e.exp_id = p.exp_id
            LEFT JOIN review_labels r ON r.flow_id = f.flow_id
            WHERE f.split = 'dos_day' AND f.ts >= '2018-02-15 09:39:30' AND e.model LIKE '%RF+XGB+AE%' AND r.flow_id IS NULL
            GROUP BY p.exp_id, version, f.label ORDER BY p.exp_id, f.label""")


@app.get("/review")
def review_page():
    return FileResponse(os.path.join(HERE, "review.html"))
