import base64, csv, json, os, re, secrets, subprocess, sys, threading, time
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
sim = {"running": False, "rate": 10, "ticks": 0, "last_error": ""}


def sim_loop():
    while True:
        if sim["running"]:
            t0 = time.time()
            try:
                r = requests.post(MODEL_API + "/predict/stored",
                                  params={"limit": sim["rate"], "split": "test"}, timeout=60)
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


def active_exp(c):
    e = c.execute(text("SELECT MAX(exp_id) FROM experiments WHERE model LIKE 'Hybrid%'")).scalar()
    if e is None:
        e = c.execute(text("SELECT MAX(exp_id) FROM experiments")).scalar()
    return e


def snapshot():
    with engine.connect() as c:
        exp = active_exp(c)
        mix = {r["predicted_label"]: int(r["n"]) for r in rows(
            c, "SELECT predicted_label, COUNT(*) AS n FROM predictions WHERE exp_id=:e GROUP BY predicted_label", e=exp)}
        open_alerts = c.execute(text(
            "SELECT COUNT(*) FROM alerts a JOIN predictions p ON p.pred_id=a.pred_id "
            "WHERE p.exp_id=:e AND a.status='new'"), {"e": exp}).scalar()
        drift_total = c.execute(text("SELECT COUNT(*) FROM drift_events WHERE exp_id=:e"), {"e": exp}).scalar()
        recent = rows(c, """SELECT p.pred_id, p.flow_id, p.predicted_label, p.final_verdict, p.confidence,
                p.rf_prob_attack, p.xgb_prob_attack, p.recon_error, p.anomaly_flag,
                f.label AS true_label, a.severity, a.status
            FROM predictions p
            LEFT JOIN flows f ON f.flow_id = p.flow_id
            LEFT JOIN alerts a ON a.pred_id = p.pred_id
            WHERE p.exp_id=:e ORDER BY p.pred_id DESC LIMIT 30""", e=exp)
        live_total = c.execute(text("""SELECT COUNT(*) FROM predictions p
            JOIN flows f ON f.flow_id=p.flow_id
            WHERE p.exp_id=:e AND f.dataset_id IS NULL AND f.label IS NULL"""), {"e": exp}).scalar() or 0
        live_recent = rows(c, """SELECT p.pred_id, p.flow_id, p.predicted_label, p.final_verdict,
                p.confidence, f.ts
            FROM predictions p JOIN flows f ON f.flow_id=p.flow_id
            WHERE p.exp_id=:e AND f.dataset_id IS NULL AND f.label IS NULL
            ORDER BY p.pred_id DESC LIMIT 20""", e=exp)
        alerts = rows(c, """SELECT a.alert_id, a.severity, a.status, p.predicted_label, p.confidence,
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
    return {"exp": exp,
            "kpi": {"total": sum(mix.values()), "mix": mix, "open_alerts": open_alerts, "drift_total": drift_total},
            "recent": recent, "live": {"total": int(live_total), "recent": live_recent},
            "alerts": alerts, "drift": drift, "series": series}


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
def sim_start(rate: int = 10):
    sim["rate"] = max(1, min(rate, 200))
    sim["running"] = True
    return sim


@app.post("/api/sim/stop")
def sim_stop():
    sim["running"] = False
    return sim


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
}
DB_LINKS = {
    "flows": "dataset_id -> datasets",
    "predictions": "exp_id -> experiments, flow_id -> flows",
    "drift_events": "exp_id -> experiments",
    "alerts": "pred_id -> predictions",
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
DATA_TEST = os.path.join(TRAIN_DIR, "ids2018")
EXCLUDABLE = ["DoS/DDoS", "PortScan", "Brute Force", "Web Attack", "Botnet"]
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
                res = build_results(run_id, run_dir, cfg, fh.read())
            with open(os.path.join(run_dir, "results.json"), "w", encoding="utf-8") as fh:
                json.dump(res, fh)
    except Exception as e:
        job["error"] = str(e)[:200]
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