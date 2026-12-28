"""WWLLN association of every row with fa_m <= 1e-3, labelled by the first chain step that rejects it.
usage: ww.py <a|b|c> <tag> <shards> <blink>   (temporary files on the node's local disk)
"""
import csv, collections, glob, gzip, json, os, subprocess, sys, tempfile
import numpy as np
from scipy.stats import beta
sat, tag, ns, blink = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
def fail(r):
    e = float(r["cpd_env"])
    for k, bad in (("S2", float(r["p_cpd"]) < 1e-3), ("S3", float(r["p_soft"]) < .05), ("S3b", float(r["p_det"]) < 1e-3), ("S4", e > 300), ("S5", float(r["nb10"]) > 1)):
        if bad: return k
    return "pass"
here = os.getcwd(); rows = []
for i in range(ns):
    with gzip.open("ana/%s_%s_%d_rows.csv.gz" % (tag, sat, i), "rt") as f: rows += [r for r in csv.DictReader(f) if float(r["log10_fa_m"]) <= (1 if fail(r) == "pass" else -3) and 100 < float(r["alt_km"]) < 900]
by = collections.defaultdict(list)
for r in rows:
    b = float(r["bin_us"]) * 1e-6
    by[r["start"][:10]].append({"start": r["start"], "stop": r["stop"], "bin_size_min": b, "bin_size_max": b, "bin_size_best": b, "delay": float(r["delay_us"]) * 1e-6,
        "count": int(float(r["count"])), "mean": float(r["mean"]), "sf": 0.0, "false_positive_per_year": float(r["fa"]),
        "position": {"longitude": float(r["lon"]), "latitude": float(r["lat"]), "altitude": float(r["alt_km"]) * 1e3}, "instrument": "GECAM-" + sat.upper()})
os.chdir(tempfile.mkdtemp(dir=os.environ.get("_CONDOR_SCRATCH_DIR", "/tmp")))
for d, v in by.items():
    o = "data/GECAM-%s/%s/%s" % (sat.upper(), d[:4], d[5:7]); os.makedirs(o, exist_ok=True)
    json.dump(sorted(v, key=lambda s: s["start"]), open("%s/%s_signals.json" % (o, d.replace("-", "")), "w"))
p = subprocess.run([blink, "wwlln", "--instrument", "gecam-" + sat], env=dict(os.environ, WWLLN_DB_PATH="/gecamfs/Exchange/GSDC/missions/AEfiles/WWLLN.db"), capture_output=True, text=True)
print("wwlln rc", p.returncode, p.stderr[-300:])
A = {x["signal"]["start"]: x["lightning"] for x in json.load(open("tgfs.json"))}
os.chdir(here); print("== GECAM-%s fa_m<=1e-3 rows %d, returned %d" % (sat.upper(), len(rows), len(A)))
g = collections.defaultdict(list)
with gzip.open("ana/%s_%s_ww.csv.gz" % (tag, sat), "wt") as f:
    w = csv.writer(f); w.writerow(["start", "tgf", "fail", "log10_fa_m", "lat", "lon", "assoc", "chance", "cov"])
    for r in rows:
        L = A.get(r["start"])
        if L is None: continue
        k, c, a, q = fail(r), bool(L.get("in_coverage", True)), int(bool(L.get("associated"))), L.get("coincidence_probability")
        w.writerow([r["start"], r["tgf"], k, r["log10_fa_m"], r["lat"], r["lon"], a, q, int(c)])
        if not c: continue
        z = "published" if r["tgf"] else ("A " if float(r["log10_fa_m"]) <= -5 else "B " if float(r["log10_fa_m"]) <= -3 else "sub ") + k
        g[z].append((a, q if q is not None else np.nan))
        if not r["tgf"] and k == "pass": g[z + " |lat|>38"].append((a, q or 0)) if abs(float(r["lat"])) > 38 else None
for z in sorted(g):
    v = np.array(g[z], float); n, k, e = len(v), int(v[:, 0].sum()), np.nansum(v[:, 1])
    lo, hi = (0 if k == 0 else beta.ppf(.025, k, n-k+1)), (1 if k == n else beta.ppf(.975, k+1, n-k))
    print("  %-20s n %5d assoc %4d = %.1f%% [%.1f, %.1f]  chance %.1f = %.1f%%" % (z, n, k, 100*k/n, 100*lo, 100*hi, e, 100*e/n))
