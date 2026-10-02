"""Chain variants on chain.py rows: truth recovery (any row in a TGF window passes)
vs background rows per day. usage: variants.py <prefix_glob> [xtruth.csv]
"""
import csv
import glob
import gzip
import math
import sys

import numpy as np

pre = sys.argv[1]
secs = sum(float(r["searched_s"]) for f in glob.glob(pre + "_ledger.csv") for r in csv.DictReader(open(f)))
day = secs / 86400
data = None
for f in glob.glob(pre + "_rows.csv.gz"):
    with gzip.open(f, "rt") as fh:
        r = csv.reader(fh)
        hdr = next(r, None)
        if hdr is None:
            continue
        if data is None:
            cols, data = hdr, {c: [] for c in hdr}
        for row in r:
            for c, v in zip(cols, row):
                data[c].append(v)
D = {c: (np.array(v, dtype=object) if c in ("start", "stop", "tgf") else np.array(v, float)) for c, v in data.items()}
n = len(D["fa"])
tg = D["tgf"]
ntruth = len({t for t in tg if t})


def binom_cdf(k, n, p):
    k, n = int(k), int(n)
    if n <= 0:
        return 1.0
    s = 0.0
    for j in range(0, k + 1):
        s += math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * math.log(max(p, 1e-300)) + (n - j) * math.log(max(1 - p, 1e-300)))
    return min(1.0, s)


hf_bg = D["bg_hard"] / np.maximum(D["bg_n"], 1)
p_soft = np.array([binom_cdf(D["hard_core"][i], D["n_core"][i], hf_bg[i]) for i in range(n)])
cpd_ratio = D["cpd_core"] / np.maximum(D["n_core"], 1)
part = (D["p3"] >= 1e-3) & ~(D["p_cpd"] < 1e-3) & (D["p2"] >= 1e-3)
notsoft = p_soft >= 1e-3
intgf = tg != ""
print("exposure %.1f d; truth TGFs with rows %d; rows %d" % (day, ntruth, n))
t = intgf
print("truth rows: hf - hf_bg p1/p5/p50 %s ; cpd_ratio p50/p95/p99/max %s" % (
    np.round(np.nanpercentile((D["hard_core"] / np.maximum(D["n_core"], 1) - hf_bg)[t & (D["fa_m"] <= 1e-3)], [1, 5, 50]), 3),
    np.round(np.nanpercentile(cpd_ratio[t & (D["fa_m"] <= 1e-3)], [50, 95, 99, 100]), 3)))


def report(name, mask):
    rec = len({x for x in tg[mask & intgf]})
    bg = (mask & ~intgf).sum()
    print("%-46s truth %3d/%d  background rows %6d  %.2f/day" % (name, rec, ntruth, bg, bg / day))


sys.path.insert(0, "/scratchfs2/gecam/guohx/team2610/gecam")
from gecam_lib import iso_to_unix, poisson_sf_ge  # noqa: E402
R_TGF = 0.10  # truth (published B TGFs) p99 of CPD/GRD in the best bin
p_cpdx = np.array([poisson_sf_ge(D["cpd_core"][i], R_TGF * D["n_core"][i]) if np.isfinite(D["cpd_core"][i]) else 1.0
                   for i in range(n)])
cpd_ok = p_cpdx >= 1e-3
T0 = np.array([iso_to_unix(x) for x in D["start"]]) + D["delay_us"] * 1e-6
ref = np.sort(T0[D["fa_m"] <= 1e-2])
nb = {w: np.searchsorted(ref, T0 + w) - np.searchsorted(ref, T0 - w) - (D["fa_m"] <= 1e-2) for w in (1, 10, 60)}
for w in (1, 10, 60):
    print("neighbours (fa_m<=1e-2) within +-%ds: truth rows p50/p95/max %s ; background(fa_m<=1e-3) p50/p95 %s" % (
        w, np.percentile(nb[w][intgf & (D["fa_m"] <= 1e-3)], [50, 95, 100]),
        np.percentile(nb[w][~intgf & (D["fa_m"] <= 1e-3)], [50, 95])))
for thr in (1e-2, 1e-3, 1e-4, 1e-5):
    fm = D["fa_m"] <= thr
    report("fa_m<=%g & cpd-test" % thr, fm & cpd_ok)
    report("fa_m<=%g & cpd-test & isolated(+-10s<=1)" % thr, fm & cpd_ok & (nb[10] <= 1))
    report("fa_m<=%g & cpd-test & isolated(+-10s<=2)" % thr, fm & cpd_ok & (nb[10] <= 2))
    report("fa_m<=%g" % thr, fm)
    report("fa_m<=%g & not-softer" % thr, fm & notsoft)
    report("fa_m<=%g & not-softer & cpd_ratio<=0.25" % thr, fm & notsoft & (cpd_ratio <= 0.25))
    report("fa_m<=%g & particle tests & not-softer" % thr, fm & part & notsoft)
print()
for thr in (1e-5, 1e-7):
    report("search fa<=%g (reference)" % thr, D["fa"] <= thr)
# residual background after fa_m<=1e-3 & not-softer
m = (D["fa_m"] <= 1e-3) & cpd_ok & (nb[10] <= 1) & ~intgf
print("\nresidual background (fa_m<=1e-3 & cpd-test & isolated):", m.sum())
for k in ("count", "bin_us", "n_core_m150", "lam_m", "n_det_hit", "cpd_core", "lat", "lon"):
    print("  %-12s %s" % (k, np.round(np.nanpercentile(D[k][m], [5, 25, 50, 75, 95]), 3) if m.any() else "-"))
for i in np.flatnonzero(m)[:40]:
    print("  %s fa_m %.2e fa %.2e count %d bin %.0f hf %.2f/%.2f cpd %d lat %.1f lon %.1f" % (
        D["start"][i], D["fa_m"][i], D["fa"][i], D["count"][i], D["bin_us"][i], D["hard_core"][i] / max(D["n_core"][i], 1),
        hf_bg[i], D["cpd_core"][i], D["lat"][i], D["lon"][i]))
if len(sys.argv) > 2:
    t0 = np.array([iso_to_unix(s) for s in D["start"]]) + D["delay_us"] * 1e-6
    for r in csv.DictReader(open(sys.argv[2])):
        u = iso_to_unix(r["UT"])
        w = np.flatnonzero((t0 >= u - 1e-3) & (t0 <= u + 3e-3))
        for i in w:
            print("xtruth %s %s: fa %.2e fa_m %.2e count %d bin %.0f p_soft %.2g part %s" % (
                r["UT"], r["src"], D["fa"][i], D["fa_m"][i], D["count"][i], D["bin_us"][i], p_soft[i], part[i]))
