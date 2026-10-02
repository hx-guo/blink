"""Truth (matched published TGFs) vs pool (2% random sample of the same days):
survival of candidate particle cuts, each against its own chance expectation.

usage: ana_cuts.py <prefix>   (reads <prefix>_truth_matched.npz, <prefix>_pool_catdays.npz)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gecam_lib import particle_tests  # noqa: E402

pre = sys.argv[1]
T = dict(np.load(pre + "_truth_matched.npz"))
P = dict(np.load(pre + "_pool_catdays.npz"))
for D in (T, P):
    e2, e3, p3, ce, pc = particle_tests(D)
    D["exp3"], D["p3"], D["cpd_exp"], D["p_cpd"] = e3, p3, ce, pc
    D["hf"] = D["hard_core"] / np.maximum(D["n_core"], 1)
    D["hf_bg"] = D["bg_hard"] / np.maximum(D["bg_n"], 1)
    D["ex_rate"] = D["n_core"] / (D["bin_us"] * 1e-6) / np.maximum(D["bg_n"] / np.maximum(D["bg_live_s"], 1e-9), 1)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


nT, nP = len(T["fa"]), len(P["fa"])
print("truth matched %d, pool sample %d" % (nT, nP))


def row(name, mt, mp):
    kt, kp = int(mt.sum()), int(mp.sum())
    lo, hi = wilson(kt, nT)
    print("%-48s truth %3d/%d=%.3f [%.3f,%.3f]  pool %.4f  enrich %.1f" % (name, kt, nT, kt / nT, lo, hi, kp / nP,
          (kt / nT) / max(kp / nP, 1e-9)))


print("\n-- single cuts --")
for b in (1, 5, 10, 20, 30, 50):
    row("bin_us >= %g" % b, T["bin_us"] >= b, P["bin_us"] >= b)
for a in (1e-2, 1e-3, 1e-4, 1e-6):
    row("p3 >= %g (f3 not beyond chance)" % a, T["p3"] >= a, P["p3"] >= a)
for a in (1e-2, 1e-3, 1e-4, 1e-6):
    row("p2 >= %g (pairs not beyond chance)" % a, T["p2"] >= a, P["p2"] >= a)
row("f3_n == 0", T["f3_n"] == 0, P["f3_n"] == 0)
for a in (1e-2, 1e-3, 1e-4):
    row("p_cpd >= %g (CPD same-stamp not beyond chance)" % a, ~(T["p_cpd"] < a), ~(P["p_cpd"] < a))
row("cpd_same0 == 0", ~(T["cpd_same0"] > 0), ~(P["cpd_same0"] > 0))
for h in (0.5, 0.6, 0.7):
    row("hard frac <= %g" % h, T["hf"] <= h, P["hf"] <= h)
row("det_max <= 0.5", T["det_max"] <= 0.5, P["det_max"] <= 0.5)
for c in (10, 15, 20, 30):
    row("count >= %d" % c, T["count"] >= c, P["count"] >= c)
for f in (1e-5, 1e-3, 1, 20):
    row("fa <= %g" % f, T["fa"] <= f, P["fa"] <= f)

print("\n-- chains --")
base_t = np.ones(nT, bool)
base_p = np.ones(nP, bool)
steps = [("bin_us >= 10", lambda D: D["bin_us"] >= 10),
         ("p3 >= 1e-3", lambda D: D["p3"] >= 1e-3),
         ("p_cpd >= 1e-3", lambda D: ~(D["p_cpd"] < 1e-3)),
         ("p2 >= 1e-3", lambda D: D["p2"] >= 1e-3),
         ("fa <= 1", lambda D: D["fa"] <= 1),
         ("fa <= 1e-5", lambda D: D["fa"] <= 1e-5)]
for name, f in steps:
    base_t &= f(T)
    base_p &= f(P)
    row("+ " + name, base_t, base_p)

print("\n-- truth distributions (p5/p50/p95) vs pool --")
for k in ("bin_us", "count", "n_core", "f2_n", "f3_n", "exp3", "cpd_core", "cpd_same0", "hf", "hf_bg", "det_max", "n_det_hit", "fa"):
    t = T[k][np.isfinite(T[k])]
    p = P[k][np.isfinite(P[k])]
    print("%-10s truth %s  pool %s" % (k, np.round(np.percentile(t, [5, 50, 95]), 4) if len(t) else "-",
                                         np.round(np.percentile(p, [5, 50, 95]), 4) if len(p) else "-"))
print("\ntruth rows failing p3>=1e-3 or p_cpd>=1e-3:")
bad = np.flatnonzero((T["p3"] < 1e-3) | (T["p_cpd"] < 1e-3))
for i in bad:
    print("  count %d bin %.1f us f3 %d exp3 %.3g p3 %.2g cpd %d same0 %d cpd_exp %.3g p_cpd %.2g" % (
        T["count"][i], T["bin_us"][i], T["f3_n"][i], T["exp3"][i], T["p3"][i], T["cpd_core"][i], T["cpd_same0"][i],
        T["cpd_exp"][i], T["p_cpd"][i]))
