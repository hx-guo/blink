"""The overflow-pair veto and the selection threshold, judged with lightning and on-board triggers.

For a candidate table with features (gbm_features.py) and WWLLN association at the true time and at
+-300 s (one row per candidate each, joined on `start`), prints

* how many candidates follow an overflow pair, per f_a band, and the association of the vetoed ones
  against the chance level and against what the TGF rate of the kept ones would give;
* truth samples: candidates matched to on-board TGF triggers, and associated ones;
* purity against f_a: (associated - chance) / r_true / N, with the binomial error of the association
  and of r_true.

Usage: gbm_veto_eval.py <feat.csv> <ww.csv> <fermigtrig.txt> <r_true> <r_true_err> [from] [to]
"""
import csv
import sys

import numpy as np

from gbm_trig_match import load_triggers


def upper95(k, n):
    """One-sided 95% Clopper-Pearson upper limit."""
    from scipy.stats import beta
    return 1.0 if k >= n else float(beta.ppf(0.95, k + 1, n - k))


def main(feat, ww, trig, r_true, r_err, d0="2000", d1="2100"):
    r_true, r_err = float(r_true), float(r_err)
    W = {r["start"]: r for r in csv.DictReader(open(ww))}
    F = [r for r in csv.DictReader(open(feat)) if d0 <= r["start"][:10] <= d1]
    n0 = len(F)
    F = [r for r in F if r["start"] in W]
    print(f"{feat} {d0}..{d1}: {n0} candidates, {len(F)} with a WWLLN row; "
          f"window counts reproduced for {sum(r['n_win'] == r['count'] for r in F)}")
    col = lambda k: np.array([float(r[k]) if r[k] not in ("", "None") else np.nan for r in F])
    fa, peak, dt, prate, bin_us = (col(k) for k in ("fa", "peak_met", "pair_dt_us", "pair_rate", "bin_us"))
    A = np.array([W[r["start"]]["assoc"] == "1" for r in F])
    C = np.array([(int(W[r["start"]]["assoc_p300"]) + int(W[r["start"]]["assoc_m300"])) / 2 for r in F])
    tgf = np.zeros(len(F), bool)
    for T, typ, _ in load_triggers(trig):
        if typ == "TGF":
            tgf |= (peak >= T - 0.017) & (peak <= T + 0.001)
    pair = np.isfinite(dt) & (dt <= 1000)
    chance = prate * (1e-3 + bin_us * 1e-6)
    print("pair rate /s: 5/50/95 %%: %s" % np.nanpercentile(prate, [5, 50, 95]).round(3))
    for lab, m in (("fa<=1e-5", fa <= 1e-5), ("1e-5..1e-3", (fa > 1e-5) & (fa <= 1e-3)),
                   ("1e-3..1", (fa > 1e-3) & (fa <= 1)), (">1", fa > 1)):
        v, k = m & pair, m & ~pair
        ra = A[k].mean() if k.any() else 0
        print(f"  {lab:>10}: n {m.sum():5d} after a pair {v.sum():4d} (chance {np.nansum(chance[m]):.2f}); vetoed associated "
              f"{A[v].sum()} (chance {C[v].sum():.1f}, {v.sum()*ra:.1f} if like the kept); kept associated {A[k].sum()} = {100*ra:.1f}%")
    for lab, m in (("trigger-matched TGFs", tgf), ("associated, fa<=1", A & (fa <= 1)), ("trigger or associated, fa<=1", (tgf | A) & (fa <= 1))):
        k, n = int((m & pair).sum()), int(m.sum())
        print(f"  truth, {lab}: {k}/{n} after a pair, < {100*upper95(k, n):.2f}% at 95%; chance {np.nansum(chance[m]):.2f}")
    print("  threshold scan     N  assoc chance  purity")
    for lab, keep in (("all", np.ones(len(F), bool)), ("veto", ~pair)):
        for t in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1):
            m = keep & (fa <= t)
            a, c, n = A[m].sum(), C[m].sum(), m.sum()
            p = (a - c) / r_true / n
            e = p * np.hypot(np.sqrt(a * (1 - a / n)) / max(a - c, 1), r_err / r_true)
            print(f"  {lab:>5} {t:7.0e} {n:6d} {a:5d} {c:5.1f}  {p:.3f} +- {e:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
