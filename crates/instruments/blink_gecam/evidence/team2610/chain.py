"""Candidate chain on a GECAM run (one satellite, a set of days), cluster-null significance.

Per candidate (rows with bin_us >= BMIN only; the rest is counted in the ledger):
  k_m   = n_core_m150 (150 ns single-linkage clusters in the best bin)
  lam_m = bg_n_m150 / bg_live_s * W            (cluster rate from the GTI-clipped background)
  p_m   = P(X >= k_m | lam_m);  fa_m = p_m * yr / W   (same trial convention as the search's fa)
plus the same-stamp / CPD tests against their own chance expectation (gecam_lib).

Truth (optional catalog): a TGF counts as recovered at a stage if ANY candidate whose best
bin starts in [UT-1 ms, UT+3 ms] passes that stage.

usage: chain.py <run> <inst> <days_file|ALL> <out_prefix> [catalog.csv] [worker workers]
writes <out>_rows.csv.gz (all bin>=BMIN rows with derived columns, fa_m<=FAM_KEEP or fa<=1)
       <out>_ledger.csv, <out>_tgf.json
"""
import csv
import glob
import gzip
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gecam_lib import iso_to_unix, read_pool, particle_tests, poisson_sf_ge  # noqa: E402

YR = 365.25 * 86400
BMIN = 10.0
FAM_KEEP = 1.0
run, inst, days_arg, out = sys.argv[1:5]
catalog = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else None
worker, workers = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (0, 1)
LO, HI = -1e-3, 3e-3

hours = sorted(glob.glob(os.path.join(run, inst, "*", "*_hours.json")))
if days_arg != "ALL":
    want = {l.strip().replace("-", "") for l in open(days_arg) if l.strip()}
    hours = [h for h in hours if os.path.basename(h)[:8] in want]
hours = hours[worker::workers]
cat = {}
if catalog:
    for c in csv.DictReader(open(catalog)):
        cat.setdefault(c["UT"][:10].replace("-", ""), []).append(c["UT"])


def logsf(k, lam):
    """log P(X>=k), Poisson, stable in the far tail."""
    if k <= 0:
        return 0.0
    if lam <= 0:
        return -math.inf
    p = poisson_sf_ge(k, lam)
    if p > 1e-280:
        return math.log(p)
    # leading terms of the tail: pmf(k) * sum_j lam^j / (k+1)...(k+j)
    lp = k * math.log(lam) - lam - math.lgamma(k + 1)
    s, term = 1.0, 1.0
    for j in range(1, 200):
        term *= lam / (k + j)
        s += term
        if term < 1e-17:
            break
    return lp + math.log(s)


rows_out = gzip.open(out + "_rows.csv.gz", "wt")
ledger = open(out + "_ledger.csv", "w")
ledger.write("day,searched_s,n_pool,n_bin\n")
tgf = {}
header = None
for h in hours:
    day = os.path.basename(h)[:8]
    js = json.load(open(h))
    pool_path = h.replace("_hours.json", "_pool.csv.gz")
    with gzip.open(pool_path, "rt") as f:
        n_pool = sum(1 for _ in f) - 1
    D = read_pool(pool_path, keep=lambda r: float(r["bin_us"]) >= BMIN)
    n = len(D["fa"])
    ledger.write("%s,%.1f,%d,%d\n" % (day, js["searched_seconds"], n_pool, n))
    if n == 0:
        for ut in cat.get(day, []):
            tgf[ut] = {"stage": [False] * 6}
        continue
    exp2, exp3, p3, ce, pc = particle_tests(D)
    W = D["bin_us"] * 1e-6
    lam = D["bg_n_m150"] / np.maximum(D["bg_live_s"], 1e-9) * W
    lfa = np.array([logsf(int(k), l) if np.isfinite(k) and np.isfinite(l) else np.nan
                    for k, l in zip(D["n_core_m150"], lam)]) + np.log(YR / W)
    fa_m = np.exp(np.clip(lfa, -700, 700))
    D["lam_m"], D["log10_fa_m"], D["fa_m"] = lam, lfa / math.log(10), fa_m
    D["exp2"], D["exp3"], D["p3"], D["cpd_exp"], D["p_cpd"] = exp2, exp3, p3, ce, pc
    D["hf"] = D["hard_core"] / np.maximum(D["n_core"], 1)
    t0 = np.array([iso_to_unix(s) for s in D["start"]]) + D["delay_us"] * 1e-6
    ok_part = (p3 >= 1e-3) & ~(pc < 1e-3) & (D["p2"] >= 1e-3)
    stages = [np.ones(n, bool), ok_part, ok_part & (fa_m <= 1), ok_part & (fa_m <= 1e-3), ok_part & (fa_m <= 1e-5),
              ok_part & (D["fa"] <= 1e-5)]
    D["tgf"] = np.full(n, "", dtype=object)
    for ut in cat.get(day, []):
        u = iso_to_unix(ut)
        w = (t0 >= u + LO) & (t0 <= u + HI)
        D["tgf"][w] = ut
        tgf[ut] = {"stage": [bool((w & s).any()) for s in stages],
                   "best_fa_m": float(np.nanmin(np.where(w & ok_part, fa_m, np.inf))) if w.any() else None}
    keep = (fa_m <= FAM_KEEP) | (D["fa"] <= 1) | (D["tgf"] != "")
    cols = [k for k in D if k not in ("start", "stop", "tgf")]
    if header is None:
        header = ["start", "stop", "tgf"] + cols
        rows_out.write(",".join(header) + "\n")
    for i in np.flatnonzero(keep):
        rows_out.write(",".join([D["start"][i], D["stop"][i], D["tgf"][i]] + ["%.6g" % D[k][i] for k in cols]) + "\n")
rows_out.close()
ledger.close()
json.dump(tgf, open(out + "_tgf.json", "w"))
print("done", inst, len(hours), "days; truth entries", len(tgf))
