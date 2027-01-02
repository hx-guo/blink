"""WWLLN association of catalogue events with their times shifted: finds clock offsets. usage: wwshift.py <tag> <out csv> <processes> ; shifts -1000..1000 ms in 8-ms steps (the association window is +-5 ms).
A shift s with associations means the lightning comes s after the recorded time."""
import csv, datetime as dt, gzip, json, os, subprocess, sys, tempfile, collections
from multiprocessing import Pool
B = os.getcwd() + "/bin/blink_w4"; SINCE = {"a": "2023-01", "b": "2024-04", "c": "2024-04"}
def shift(s, ms):
    h, _, f = s.rstrip("Z").partition("."); ns = int((f + "0" * 9)[:9]) + ms * 1000000; t = dt.datetime.fromisoformat(h) + dt.timedelta(seconds=ns // 10**9)
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + "%09dZ" % (ns % 10**9)
def run(a):
    sat, ms, R = a; L = tempfile.mkdtemp(dir=os.environ.get("_CONDOR_SCRATCH_DIR", "/tmp")); by = collections.defaultdict(list); back = {}
    for r in R:
        b = float(r["bin_us"]) * 1e-6; s = shift(r["start"], ms); back[s] = r["start"]
        by[s[:10]].append({"start": s, "stop": shift(r["stop"], ms), "bin_size_min": b, "bin_size_max": b, "bin_size_best": b, "delay": float(r["delay_us"]) * 1e-6, "count": int(float(r["count"])), "mean": float(r["mean"]), "sf": 0.0, "false_positive_per_year": float(r["fa"]),
            "position": {"longitude": float(r["lon"]), "latitude": float(r["lat"]), "altitude": float(r["alt_km"]) * 1e3}, "instrument": "GECAM-" + sat.upper()})
    for d, v in by.items():
        o = L + "/data/GECAM-%s/%s/%s" % (sat.upper(), d[:4], d[5:7]); os.makedirs(o, exist_ok=True); json.dump(sorted(v, key=lambda s: s["start"]), open("%s/%s_signals.json" % (o, d.replace("-", "")), "w"))
    p = subprocess.run([B, "wwlln", "--instrument", "gecam-" + sat], cwd=L, env=dict(os.environ, BLINK_THREADS="2", WWLLN_DB_PATH="/gecamfs/Exchange/GSDC/missions/AEfiles/WWLLN.db"), capture_output=True, text=True)
    if p.returncode: return sat, ms, None, p.stderr[-200:]
    out = [back[x["signal"]["start"]] for x in json.load(open(L + "/tgfs.json")) if x["lightning"].get("associated")]; subprocess.run(["rm", "-rf", L]); return sat, ms, out, len(back)
if __name__ == "__main__":
    T = []
    for s in "abc":
        R = [r for r in csv.DictReader(gzip.open("ana/%s_%s_catalog.csv.gz" % (sys.argv[1], s), "rt")) if SINCE[s] <= r["start"] < "2025"]; print(s, len(R), flush=True); T += [(s, m, R) for m in range(-1000, 1001, 8)]
    with open(sys.argv[2], "w") as o, Pool(int(sys.argv[3])) as p:
        w = csv.writer(o); w.writerow(["sat", "shift_ms", "start"]); bad = 0
        for s, m, x, n in p.imap_unordered(run, T):
            if x is None: bad += 1; print("ERR", s, m, n, flush=True); continue
            w.writerows((s, m, y) for y in x)
    print("WWSHIFT_END bad", bad)
