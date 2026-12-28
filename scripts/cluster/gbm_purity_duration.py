"""Purity and completeness against the f_a threshold, with the WWLLN association rate of TGFs taken
per duration.

The association rate of real TGFs falls from 65% below 50 us to 5% above 400 us (short TGFs are
seen by the network more often), so one rate for the whole sample misjudges any selection that
changes the mix of durations.  Here r(d) comes from the catalogue-matched significant candidates in
five bins of the best-bin width, and the number of real TGFs in a selection is the sum over the bins
of (associated - chance) / r(d).  Errors: half the 16-84% range of 300 bootstrap resamplings of the
candidates, r(d) included.  Selections: with and without the overflow-pair veto.

Usage: gbm_purity_duration.py <feat.csv> <ww.csv> <ours.csv> <cat.csv>
  ours.csv, cat.csv: from gbm_truth_eval.py (in_cat per candidate; reachable catalogue entries)
"""
import csv
import sys

import numpy as np

EDGES = np.array([50, 100, 200, 400])
THRESHOLDS = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1)


def main(feat, ww, ours, cat):
    W = {r["start"]: r for r in csv.DictReader(open(ww))}
    O = {r["start"]: r["in_cat"] == "1" for r in csv.DictReader(open(ours))}
    F = [r for r in csv.DictReader(open(feat)) if r["start"] in W and r["start"] in O]
    reach = [r for r in csv.DictReader(open(cat)) if r["reachable"] == "1"]
    fa = np.array([float(r["fa"]) for r in F])
    dt = np.array([float(r["pair_dt_us"] or "nan") for r in F])
    pair = np.isfinite(dt) & (dt <= 1000)
    d = np.digitize([float(r["bin_us"]) for r in F], EDGES)
    ic = np.array([O[r["start"]] for r in F])
    A = np.array([float(W[r["start"]]["assoc"]) for r in F])
    C = np.array([(float(W[r["start"]]["assoc_p300"]) + float(W[r["start"]]["assoc_m300"])) / 2 for r in F])
    net = A - C
    ref = (fa <= 1e-5) & ic & ~pair
    rng = np.random.default_rng(1)
    n = len(F)

    def rates(w):
        return np.bincount(d, w * ref * net, 5) / np.maximum(np.bincount(d, w * ref, 5), 1e-9)

    ones = np.ones(n)
    boots = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(300)]
    r0, rb = rates(ones), [rates(w) for w in boots]
    print(f"{feat}: {n} candidates; catalogue TGFs on searched days {len(reach)}")
    print("r(d) for <50, 50-100, 100-200, 200-400, >400 us:", r0.round(3))

    def spread(m):
        with np.errstate(divide="ignore", invalid="ignore"):
            lo, hi = np.nanpercentile([purity(m, w, r) for w, r in zip(boots, rb)], [16, 84])
        return (hi - lo) / 2

    def purity(m, w, r):
        return float((np.bincount(d, w * m * net, 5) / r).sum() / (w * m).sum())

    print("  veto    fa<=      N  in cat  complete  purity            out of catalogue: N, purity")
    for lab, keep in (("off", ones > 0), ("on", ~pair)):
        for t in THRESHOLDS:
            m = keep & (fa <= t)
            e = spread(m)
            x = m & ~ic
            ex = spread(x)
            print(f"  {lab:>4} {t:7.0e} {m.sum():6d} {(m & ic).sum():6d}   {100 * (m & ic).sum() / len(reach):5.1f}%   "
                  f"{purity(m, ones, r0):.3f} +- {e:.3f}   {x.sum():5d}  {purity(x, ones, r0):.2f} +- {ex:.2f}")
    m = ~pair & (fa <= 1e-5)
    print("  veto on, fa<=1e-5 by duration: N, in cat, purity")
    for k, name in enumerate(("<50", "50-100", "100-200", "200-400", ">400")):
        q = m & (d == k)
        print(f"   {name:>8} us {q.sum():5d} {(q & ic).sum():5d}  {net[q].sum() / r0[k] / q.sum():.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
