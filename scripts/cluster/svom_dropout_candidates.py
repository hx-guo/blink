"""Which SVOM candidates have an unmarked dropout inside their background window (OPEN-QUESTIONS §36/§37).

Inputs: the gap survey (gaps_*.csv from svom_gap_survey.py, concatenated) and the v8 pool JSON.
A gap counts as a dropout when mu = gap_len * local admitted rate >= MU_MIN (Poisson
probability exp(-mu)); the survey lists every admitted-event gap > 10 ms.

Per candidate: background window = [peak_start - 0.5 s, peak_stop + 0.5 s] minus the
hollow [peak_start - 5 ms, peak_stop + 5 ms], where peak = [start + delay, + bin_size_best]
(the window the search used for count/mean).  GTI clamping is ignored (dropouts are
inside GTI segments).  The dropout overlap d shrinks the live time from L to L - d while the
background count is unchanged (no admitted events in a dropout), so the corrected
expectation is mean * L / (L - d).  Reported: overlap, max dropout length in the window,
fa with p = P(X >= count) (the §35 fix) at the old mean and at the corrected mean.

Usage: svom_dropout_candidates.py <gaps.csv> <pool.json> <out.csv> [MU_MIN]
"""
import bisect
import csv
import datetime as dt
import json
import sys

import numpy as np
from scipy.stats import poisson

EPOCH = dt.datetime(2017, 1, 1)
YEAR = 365.25 * 86400.0


def met(s):
    s = s.rstrip("Z")
    w, _, f = s.partition(".")
    return (dt.datetime.strptime(w, "%Y-%m-%dT%H:%M:%S") - EPOCH).total_seconds() + (float("0." + f) if f else 0.0)


gaps_path, pool_path, out_path = sys.argv[1:4]
MU_MIN = float(sys.argv[4]) if len(sys.argv) > 4 else 30.0
g = []
for r in csv.DictReader(open(gaps_path)):
    if r["file"] == "file":
        continue
    L, R = float(r["gap_len"]), float(r["rate_keep"])
    if np.isfinite(R) and L * R >= MU_MIN:
        g.append((float(r["gap_start"]), float(r["gap_start"]) + L))
g.sort()
gs = [a for a, _ in g]
print("dropouts with mu >= %g: %d" % (MU_MIN, len(g)))

pool = json.load(open(pool_path))
out = open(out_path, "w")
out.write("start,fa_v8,count,mean,bin_ms,in_cov,assoc,is_train,overlap_s,max_dropout_s,fa_fix,mean_corr,fa_fix_corr\n")
n_hit = 0
for x in pool:
    s = x["signal"]
    t0 = met(s["start"]) + s["delay"]
    t1 = t0 + s["bin_size_best"]
    w0, w1 = t0 - 0.5, t1 + 0.5
    h0, h1 = t0 - 0.005, t1 + 0.005
    L = (w1 - w0) - (h1 - h0)
    ov, mx = 0.0, 0.0
    i = bisect.bisect_left(gs, w0 - 100.0)
    while i < len(g) and g[i][0] < w1:
        a, b = g[i]
        o = max(0.0, min(b, w1) - max(a, w0)) - max(0.0, min(b, h1) - max(a, h0))
        if o > 0:
            ov += o
            mx = max(mx, b - a)
        i += 1
    trials = YEAR / s["bin_size_best"]
    c, m = s["count"], s["mean"]
    fa_fix = poisson.sf(c - 1, m) * trials
    mc = m * L / (L - ov) if ov < L else float("inf")
    fa_corr = poisson.sf(c - 1, mc) * trials
    if ov > 0:
        n_hit += 1
    out.write("%s,%.6g,%d,%.6g,%.4f,%d,%d,%d,%.6f,%.6f,%.6g,%.6g,%.6g\n" % (
        s["start"], s["false_positive_per_year"], c, m, s["bin_size_best"] * 1e3,
        int(x["lightning"]["in_coverage"]), int(x["lightning"]["associated"]), int(x["train"]["is_train"]),
        ov, mx, fa_fix, mc, fa_corr))
print("candidates with a dropout in the background window: %d / %d" % (n_hit, len(pool)))
