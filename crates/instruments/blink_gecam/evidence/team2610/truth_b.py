"""GECAM-B: published catalog (147, Zhao+2023) vs the run's candidate pools.

For each catalog TGF: candidates whose best bin starts in [UT-1 ms, UT+3 ms]
(asymmetric window, OPEN-QUESTIONS 10); keep the most significant one.
Chance matches = pool rate x 4 ms x N, reported next to recall.
Also writes the same-day pool (all candidates of the catalog days) features summary,
so every cut can be read as (truth survival, pool survival).

usage: truth_b.py <run_dir> <catalog.csv> <out_prefix>
"""
import csv
import datetime as dt
import gzip
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gecam_lib import iso_to_unix, read_pool, particle_tests  # noqa: E402

run, catalog, out = sys.argv[1:4]
LO, HI = -1e-3, 3e-3
SAMPLE = 0.02  # pool rows kept for the survival table (uniform random subsample)
n_pool_total = 0
cat = list(csv.DictReader(open(catalog)))
by_day = {}
for c in cat:
    by_day.setdefault(c["UT"][:10], []).append(c)

truth_rows = []
pool_parts = []
n_missing_day = 0
pool_seconds = 0.0
import json
for day, entries in sorted(by_day.items()):
    y, m, d = day.split("-")
    p = os.path.join(run, "gecam-b", y, "%s%s%s_pool.csv.gz" % (y, m, d))
    h = os.path.join(run, "gecam-b", y, "%s%s%s_hours.json" % (y, m, d))
    if not os.path.exists(h):
        n_missing_day += len(entries)
        for c in entries:
            truth_rows.append({"UT": c["UT"], "status": "day_not_done"})
        continue
    pool_seconds += json.load(open(h))["searched_seconds"]
    secs = set()
    for c in entries:
        u = iso_to_unix(c["UT"])
        for k in (-1, 0, 1):
            secs.add(dt.datetime.fromtimestamp(int(u) + k, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"))
    rng = random.Random(day)
    flags = []

    def keep(row):
        near = row["start"][:19] in secs
        samp = rng.random() < SAMPLE
        if near or samp:
            flags.append(samp)
            return True
        return False

    pool = read_pool(p, keep)
    n_day = sum(1 for _ in gzip.open(p, "rt")) - 1
    n_pool_total += n_day
    t0 = np.array([iso_to_unix(s) for s in pool["start"]]) + pool["delay_us"] * 1e-6
    pool["t0"] = t0
    samp = np.array(flags, bool)
    pool_parts.append({k: v[samp] for k, v in pool.items()})
    for c in entries:
        ut = iso_to_unix(c["UT"])
        sel = np.flatnonzero((t0 >= ut + LO) & (t0 <= ut + HI))
        row = {"UT": c["UT"], "NetCounts": c["NetCounts"], "Duration_us": c["Duration_us"],
               "HR200": c["HardnessRatio_200keV"], "CPDratio": c["CPDtoGRDcountsRatio"],
               "n_match": len(sel)}
        if len(sel) == 0:
            row["status"] = "no_candidate"
        else:
            j = sel[np.argmin(pool["fa"][sel])]
            row["status"] = "matched"
            row["dt_us"] = (t0[j] - ut) * 1e6
            for k in ["bin_us", "count", "mean", "fa", "n_core", "n_det_hit", "f2_n", "f3_n", "max_mult", "q",
                      "hard_core", "bg_n", "bg_hard", "bg_live_s", "cpd_core", "cpd_same0", "cpd_near100ns",
                      "det_max", "lat", "lon"]:
                row[k] = pool[k][j]
            row["start"] = pool["start"][j]
        truth_rows.append(row)

keys = sorted({k for r in truth_rows for k in r})
with open(out + "_truth.csv", "w") as f:
    w = csv.DictWriter(f, keys)
    w.writeheader()
    w.writerows(truth_rows)

n_pool = n_pool_total
rate = n_pool / pool_seconds if pool_seconds else float("nan")
matched = [r for r in truth_rows if r.get("status") == "matched"]
print("catalog %d, day not done %d, matched %d, no candidate %d" % (len(cat), n_missing_day, len(matched),
      sum(1 for r in truth_rows if r.get("status") == "no_candidate")))
print("pool on these days: %d candidates / %.0f s = %.3f /s; chance matches expected %.2f" % (
    n_pool, pool_seconds, rate, rate * (HI - LO) * (len(cat) - n_missing_day)))

# combined pool arrays for the survival table
if pool_parts:
    P = {k: np.concatenate([p[k] for p in pool_parts]) for k in pool_parts[0] if k not in ("start", "stop")}
    T = {k: np.array([float(r[k]) for r in matched]) for k in ["bin_us", "count", "mean", "fa", "n_core", "f2_n",
         "f3_n", "q", "hard_core", "bg_n", "bg_hard", "bg_live_s", "cpd_core", "cpd_same0", "det_max", "n_det_hit"]}
    np.savez_compressed(out + "_pool_catdays.npz", **P)
    np.savez_compressed(out + "_truth_matched.npz", **T)
    print("saved npz")
