"""Proposed GECAM selection (team2610), applied to chain.py rows. Every step is counted.

Steps (all rows already have bin_us >= 10 us, OPEN-QUESTIONS 30):
 S1 fa_m <= 1e-3        significance against the 150 ns cluster null (Poisson, section 22)
 S2 CPD test            CPD/GRD not above a true-TGF response: P(X>=cpd | R_TGF*n) >= 1e-3
 S3 not softer          hard (>=200 keV) fraction not below local background at one-sided p < 0.05
 S4 CPD environment     CPD background <= 300 c/s per CPD detector
 S5 isolated            <= 1 other fa_m <= 1e-2 row within +-10 s
Tiers: A = fa_m <= 1e-5 ; B = 1e-5 < fa_m <= 1e-3 (catalogue only with WWLLN, if available)

usage: final_chain.py <rows_glob_prefix> <sat a|b|c> <out_prefix> [assoc.csv]
"""
import csv
import glob
import gzip
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gecam_lib import iso_to_unix, poisson_sf_ge  # noqa: E402

pre, sat, out = sys.argv[1:4]
assoc = {}
if len(sys.argv) > 4:
    assoc = {r["start"]: r for r in csv.DictReader(open(sys.argv[4]))}
# CPD/GRD detector counts; R_TGF measured on published GECAM-B TGFs (p99 of CPD/GRD), scaled by
# the CPD/GRD detector-count ratio for the other satellites (OPEN-QUESTIONS 31 rule 2).
NCPD, NGRD = {"a": (8, 25), "b": (8, 25), "c": (2, 12)}[sat]
R_TGF = 0.10 * (NCPD / NGRD) / (8 / 25)
CPD_ENV = 300.0 * NCPD

secs = sum(float(r["searched_s"]) for f in glob.glob(pre + "_ledger.csv") for r in csv.DictReader(open(f)))
day = secs / 86400
rows, hdr = [], None
for f in sorted(glob.glob(pre + "_rows.csv.gz")):
    with gzip.open(f, "rt") as fh:
        r = csv.reader(fh)
        h = next(r, None)
        if h is None:
            continue
        hdr = h
        rows.extend(r)
ix = {c: i for i, c in enumerate(hdr)}
g = lambda c: np.array([float(x[ix[c]]) for x in rows])
start = np.array([x[ix["start"]] for x in rows], dtype=object)
tgf = np.array([x[ix["tgf"]] for x in rows], dtype=object)
fa_m, n, cpd = g("fa_m"), g("n_core"), g("cpd_core")
hard, bgn, bgh = g("hard_core"), g("bg_n"), g("bg_hard")
cpd_bg = g("n_acd_bg") / 2.0  # nominal 2 s audit window (section 4b)
t0 = np.array([iso_to_unix(s) for s in start]) + g("delay_us") * 1e-6


def binom_cdf(k, nn, p):
    k, nn = int(k), int(nn)
    s = 0.0
    for j in range(0, k + 1):
        s += math.exp(math.lgamma(nn + 1) - math.lgamma(j + 1) - math.lgamma(nn - j + 1)
                      + j * math.log(max(p, 1e-300)) + (nn - j) * math.log(max(1 - p, 1e-300)))
    return min(1.0, s)


S1 = fa_m <= 1e-3
p_cpd = np.array([poisson_sf_ge(c, R_TGF * k) if np.isfinite(c) else 1.0 for c, k in zip(cpd, n)])
S2 = p_cpd >= 1e-3
hf_bg = bgh / np.maximum(bgn, 1)
p_soft = np.array([binom_cdf(h, k, b) if s else 1.0 for h, k, b, s in zip(hard, n, hf_bg, S1)])
SOFT_P = float(os.environ.get("SOFT_P", "0.05"))
S3 = p_soft >= SOFT_P
# detector spread: top-detector share not above a true TGF's (B truth max 0.136 on 25 GRD), scaled by 25/NGRD
S_TGF = 0.136 * 25.0 / NGRD
det_max, n_win = g("det_max"), g("n")
p_det = np.array([1.0 - binom_cdf(math.ceil(dm * nw - 1e-9) - 1, nw, S_TGF) if (s and np.isfinite(dm) and nw > 0) else 1.0
                  for dm, nw, s in zip(det_max, n_win, S1)])
S3b = p_det >= 1e-3
S4 = ~(cpd_bg > CPD_ENV)  # NaN (no CPD product) passes, counted below
ref = np.sort(t0[fa_m <= 1e-2])
nb10 = np.searchsorted(ref, t0 + 10) - np.searchsorted(ref, t0 - 10) - (fa_m <= 1e-2)
S5 = nb10 <= 1
truth = set(t for t in tgf if t)
intgf_all = tgf != ""
print("sat %s exposure %.2f d rows(bin>=10us, kept) %d; R_TGF %.3f; CPD env %.0f c/s; rows without CPD %d" % (
    sat, day, len(rows), R_TGF, CPD_ENV, int(np.isnan(cpd).sum())))
mask = np.ones(len(rows), bool)
steps = (("S1 fa_m<=1e-3", S1), ("S2 CPD vs TGF response", S2), ("S3 not softer", S3),
         ("S3b detector spread", S3b), ("S4 CPD environment", S4), ("S5 isolated +-10 s", S5))
for name, s in steps:
    mask &= s
    nt = len({t for t in tgf[mask] if t})
    nbg = (mask & (tgf == "")).sum()
    print("  %-26s rows %6d  (%.2f/day)  published-TGF recovered %d/%d" % (name, mask.sum(), mask.sum() / day, nt, len(truth)))
print("  marginal (N-1): rows / published TGFs removed by this step ALONE, all others applied")
for j, (name, s) in enumerate(steps):
    others = np.ones(len(rows), bool)
    for k, (_, t) in enumerate(steps):
        if k != j:
            others &= t
    rem = others & ~s
    lost = {t for t in tgf[others & intgf_all] if t} - {t for t in tgf[others & s] if t}
    print("    %-26s background rows %5d  published TGFs lost %d" % (name, (rem & (tgf == "")).sum(), len(lost)))
tierA = mask & (fa_m <= 1e-5)
tierB = mask & (fa_m > 1e-5)
print("  tier A (fa_m<=1e-5) %d (%.2f/day); tier B (1e-5..1e-3) %d (%.2f/day)" % (
    tierA.sum(), tierA.sum() / day, tierB.sum(), tierB.sum() / day))
cols = ["start", "tgf", "tier", "fa_m", "log10_fa_m", "fa", "count", "bin_us", "n_core_m150", "lam_m", "lat", "lon",
        "alt_km", "cpd_core", "hard_core", "n_core", "bg_n", "bg_hard", "n_det_hit", "p_cpd_tgf", "p_soft", "nb10",
        "associated", "coincidence_probability"]
with open(out + "_selected.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for i in np.flatnonzero(mask):
        a = assoc.get(start[i], {})
        w.writerow([start[i], tgf[i], "A" if fa_m[i] <= 1e-5 else "B"] +
                   ["%.6g" % fa_m[i], "%.3f" % math.log10(max(fa_m[i], 1e-300))] +
                   [x[ix[c]] for c in ("fa", "count", "bin_us", "n_core_m150", "lam_m", "lat", "lon", "alt_km", "cpd_core",
                                       "hard_core", "n_core", "bg_n", "bg_hard", "n_det_hit") for x in [rows[i]]] +
                   ["%.3g" % p_cpd[i], "%.3g" % p_soft[i], int(nb10[i]), a.get("associated", ""),
                    a.get("coincidence_probability", "")])
print("wrote", out + "_selected.csv")
with open(out + "_selected_full.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(hdr + ["tier"])
    for i in np.flatnonzero(mask):
        w.writerow(rows[i] + ["A" if fa_m[i] <= 1e-5 else "B"])
