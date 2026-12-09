"""Measure latency, throughput and resource use of the model API and the live scoring pipeline."""
import argparse, json, os, platform, time
import psutil
import requests
from sqlalchemy import create_engine, text

ap = argparse.ArgumentParser()
ap.add_argument("--api", default="http://127.0.0.1:8001")
ap.add_argument("--db", default="mysql+pymysql://root:@127.0.0.1:3306/nids")
ap.add_argument("--rates", default="10,50,100")
ap.add_argument("--seconds", type=int, default=20)
ap.add_argument("--reps", type=int, default=30)
args = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
engine = create_engine(args.db)


def pct(v, q):
    s = sorted(v)
    return s[int(round(q * (len(s) - 1)))]


def mean(v):
    return sum(v) / len(v)


def find_backend():
    best = None
    for p in psutil.process_iter(["pid", "cmdline"]):
        cl = " ".join(p.info["cmdline"] or [])
        if "uvicorn" in cl and "main:app" in cl:
            try:
                m = p.memory_info().rss
            except Exception:
                continue
            if best is None or m > best[1]:
                best = (p, m)
    return best[0] if best else None


def count_predictions():
    with engine.connect() as c:
        return c.execute(text("SELECT COUNT(*) FROM predictions")).scalar()


# ---------- sample flows to send ----------
with engine.connect() as c:
    rows = c.execute(text("SELECT features FROM flows WHERE split='test' ORDER BY flow_id LIMIT 200")).fetchall()
pool = [json.loads(r[0]) if isinstance(r[0], str) else r[0] for r in rows]
if len(pool) < 200:
    raise SystemExit("Need at least 200 flows with split='test' in the flows table.")
try:
    h = requests.get(args.api + "/health", timeout=10).json()
except Exception as e:
    raise SystemExit("Cannot reach the model API at %s: %s" % (args.api, e))
print("Model API health:", h)


def batch(n, start=0):
    return requests.post(args.api + "/predict/batch", params={"store": "false"},
                         json={"flows": [{"features": f} for f in pool[start:start + n]]}, timeout=120)


r = batch(5)
if not r.ok:
    raise SystemExit("Batch call failed: HTTP %s\n%s" % (r.status_code, r.text[:400]))
for _ in range(3):
    batch(10)

# ---------- Part A: model API alone ----------
print("\nPart A: model API alone (store=false, no database writes), %d calls per batch size" % args.reps)
lat_rows = []
for n in (1, 10, 50, 100, 200):
    ms = []
    for i in range(args.reps):
        start = (i * n) % max(1, len(pool) - n + 1)
        t0 = time.perf_counter()
        r = batch(n, start)
        ms.append((time.perf_counter() - t0) * 1000)
        if not r.ok:
            raise SystemExit("Batch call failed: HTTP %s\n%s" % (r.status_code, r.text[:400]))
    mu = mean(ms)
    row = {"batch": n, "p50": round(pct(ms, 0.5), 1), "p95": round(pct(ms, 0.95), 1), "mean": round(mu, 1),
           "per_flow": round(mu / n, 2), "throughput": round(n / (mu / 1000), 1)}
    lat_rows.append(row)
    print("  batch %3d | median %7.1f ms | p95 %7.1f ms | %6.2f ms per flow | %8.1f flows/s" %
          (n, row["p50"], row["p95"], row["per_flow"], row["throughput"]))

# ---------- Part B: full pipeline (what the live monitor does) ----------
proc = find_backend()
if proc is None:
    print("\n(Could not find the backend process, CPU and memory will be skipped)")
rates = [int(x) for x in args.rates.split(",")]
pipe_rows = []
print("\nPart B: full pipeline (/predict/stored: scoring + MySQL writes), %d seconds per rate" % args.seconds)
for rate in rates:
    c0 = count_predictions()
    calls, cpu, mem, syscpu = [], [], [], []
    if proc:
        proc.cpu_percent(None)
    psutil.cpu_percent(None)
    t_start = time.perf_counter()
    for _ in range(args.seconds):
        t0 = time.perf_counter()
        r = requests.post(args.api + "/predict/stored", params={"limit": rate, "split": "test"}, timeout=120)
        dt = time.perf_counter() - t0
        if not r.ok:
            raise SystemExit("Scoring call failed: HTTP %s\n%s" % (r.status_code, r.text[:400]))
        calls.append(dt * 1000)
        time.sleep(max(0.0, 1.0 - dt))
        if proc:
            try:
                cpu.append(proc.cpu_percent(None))
                mem.append(proc.memory_info().rss / 1e6)
            except psutil.Error:
                proc = None
        syscpu.append(psutil.cpu_percent(None))
    elapsed = time.perf_counter() - t_start
    scored = count_predictions() - c0
    if scored == 0:
        raise SystemExit("No flows were scored. Press Reset demo data on the monitor so the test flows are unscored, then run again.")
    if scored < rate * args.seconds * 0.9 and max(calls) <= 1000:
        print("  WARNING: fewer flows scored than expected, the unscored test flows may be running out (press Reset demo data).")
    row = {"rate": rate, "achieved": round(scored / elapsed, 1), "scored": int(scored),
           "p50": round(pct(calls, 0.5), 0), "p95": round(pct(calls, 0.95), 0), "max": round(max(calls), 0),
           "kept_up": round(sum(1 for x in calls if x <= 1000) / len(calls) * 100),
           "cpu_mean": round(mean(cpu)) if cpu else None, "cpu_max": round(max(cpu)) if cpu else None,
           "sys_cpu": round(mean(syscpu)), "mem_mb": round(max(mem)) if mem else None}
    pipe_rows.append(row)
    print("  target %3d/s | achieved %6.1f/s | call median %5.0f ms, p95 %5.0f ms, max %5.0f ms | kept up in %3d%% of seconds | backend CPU %s%% of one core | memory %s MB" %
          (rate, row["achieved"], row["p50"], row["p95"], row["max"], row["kept_up"], row["cpu_mean"], row["mem_mb"]))

# ---------- save a run file for the Results page ----------
env = {"cpu": platform.processor() or platform.machine(), "logical_cores": psutil.cpu_count(logical=True),
       "ram_gb": round(psutil.virtual_memory().total / 1e9, 1), "os": platform.platform()}
single = lat_rows[0]
tk = ["Single-flow latency through the model API (no database writes): %.0f ms median, %.0f ms at the 95th percentile." % (single["p50"], single["p95"])]
for p in pipe_rows:
    tk.append("Target %d flows/s: scored %.1f flows/s end to end (scoring plus database writes). A call took %.0f ms at the median and %.0f ms at the 95th percentile, and finished within one second in %d%% of cycles."
              % (p["rate"], p["achieved"], p["p50"], p["p95"], p["kept_up"]))
tk.append("Limits: one laptop, with the model API, MySQL and the load generator sharing its CPU and memory. Flows are replayed from the database, not captured live. The monitor page refreshes once per second, so display lag is bounded by that interval, but it was not measured separately. Each setting was run once.")

run_id = "benchmark_" + time.strftime("%Y%m%d_%H%M%S")
res = {"run_id": run_id, "title": "Throughput, latency and resource use", "created": time.strftime("%Y-%m-%d %H:%M"),
       "source": "Measured with benchmark.py on one laptop",
       "config": {"models": ["Live model API (Random Forest + XGBoost + autoencoder)"],
                  "test": ["IDS2025 test flows replayed from MySQL", "%d seconds per stream rate" % args.seconds]},
       "takeaways": tk,
       "benchmark": {"sub": "Measured on %s logical cores and %s GB RAM (%s). The model API, MySQL and the load generator all run on this machine." % (env["logical_cores"], env["ram_gb"], env["os"]),
                     "latency": lat_rows, "pipeline": pipe_rows, "env": env}}
cands = [os.path.join(HERE, "..", "backend", "dashboard", "runs"), os.path.join(HERE, "..", "dashboard", "runs"),
         os.path.join(HERE, "..", "..", "backend", "dashboard", "runs")]
base = next((os.path.abspath(c) for c in cands if os.path.isdir(c)), HERE)
d = os.path.join(base, run_id)
os.makedirs(d, exist_ok=True)
json.dump(res, open(os.path.join(d, "results.json"), "w"), indent=1)
print("\nSaved:", os.path.join(d, "results.json"))