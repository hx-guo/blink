"""What the higher of the two sides would do to all catalogue events, without a decision; method in gecam.md section 13. usage: py.sh sidestat.py <dir of catev.py>"""
import csv, math, sys
import numpy as np
from scipy.stats import binom, poisson
from candgap import YR, logsf
O = sys.argv[1]; E = list(csv.DictReader(open(O + "/events.csv"))); LIVE, NUM, P0 = .05, 25, 6e-5; Q = (1, 1.1, 1.2, 1.3, 1.5, 2, 3); rng = np.random.default_rng(20261231)
def lfa(k, lam, W): return (logsf(np.asarray(k, float), np.asarray(lam, float)) + np.log(YR / W)) / math.log(10)
def pval(a, b, La, Lb):   # two-sided, normal approximation avoided
    n = a + b; p = La / (La + Lb); return np.minimum(1, 2 * np.minimum(binom.cdf(a, n, p), binom.sf(a - 1, n, p)))
for s in "abc":
    z = np.load("%s/lc_%s.npz" % (O, s))
    N, L, C, S = z["side_n"], z["side_live"], z["ctl_n"], list(z["start"]); R = [r for r in E if r["inst"][-1] == s and r["lc_index"]]; assert [r["start"] for r in R] == S
    f = lambda c: np.array([float(r[c]) for r in R]); W = f("bin_us") * 1e-6; core = f("n_core_m150"); rec = f("bg_n_m150"); live = f("bg_live_s"); pub = np.array([bool(r["published"]) for r in R]); lit = np.array([r["lightning"] == "1" for r in R])
    print("== GECAM-" + s.upper(), len(R), "| cluster count differs from the search:", int((N.sum(1) != rec).sum()), "by > 1 %:", int((abs(N.sum(1) - rec) > .01 * rec).sum()))
    k = rec / np.maximum(N.sum(1), 1); n = N * k[:, None]; use = (L >= LIVE) & (n >= NUM); rate = np.where(use, n / np.maximum(L, 1e-9), 0); comb = rec / live; hi = np.maximum(rate.max(1), comb); both = use.all(1)
    q = np.where(both, rate.max(1) / np.where(both, rate.min(1), 1), 1); p = np.where(both, pval(N[:, 0], N[:, 1], np.maximum(L[:, 0], 1e-9), np.maximum(L[:, 1], 1e-9)), 1); base = lfa(core, comb * W, W); new = lfa(core, hi * W, W)
    print("   largest |recomputed - recorded| log10 fa_m %.3g ; sides both usable %d, one %d, none %d" % (abs(base - f("log10_fa_m")).max(), both.sum(), (use.sum(1) == 1).sum(), (use.sum(1) == 0).sum())); print("   ratio of the sides, percentiles 50 90 99 100:", np.percentile(q, [50, 90, 99, 100]).round(3), "p < 6e-5:", int((p < P0).sum()))
    def rep(name, on):
        x = on & (new > -5); print("   %-22s used on %4d, leaves %3d (published %d, lightning %d)" % (name, on.sum(), x.sum(), (x & pub).sum(), (x & lit).sum())); return x
    x = rep("always", np.ones(len(R), bool)); rep("only p < 6e-5", p < P0)
    for g in Q[1:]: rep("p < 6e-5 and q > %.1f" % g, (p < P0) & (q > g))
    for i in np.flatnonzero(x): print("      ", R[i]["inst"], R[i]["start"], "log10 fa_m %.2f -> %.2f q %.2f p %.1e sides %s published %s lightning %s" % (base[i], new[i], q[i], p[i], N[i].tolist(), R[i]["published"] or "-", R[i]["lightning"]))
    # harm 1: constant background, sides drawn from the combined rate of the event itself
    M = 2000; La, Lb = np.maximum(L, 1e-3).T; loss = {g: 0. for g in ("always",) + Q}; onn = dict(loss)
    for i in range(len(R)):
        if not both[i]: continue
        a, b = rng.poisson(comb[i] * La[i], M), rng.poisson(comb[i] * Lb[i], M); c = (a + b) / (La[i] + Lb[i]); ra, rb = a / La[i], b / Lb[i]; m = np.maximum(np.maximum(ra, rb), c); ch = lfa(core[i], c * W[i], W[i]) <= -5; dead = ch & (lfa(core[i], m * W[i], W[i]) > -5); pp = pval(a, b, La[i], Lb[i]); qq = np.maximum(ra, rb) / np.maximum(np.minimum(ra, rb), 1e-9)
        loss["always"] += dead.mean()
        for g in Q: o = (pp < P0) & (qq > g); onn[g] += o.mean(); loss[g] += (dead & o).mean()
    print("   constant background, expected losses in the catalogue: always %.2f (%.2f %%) ; " % (loss["always"], 100 * loss["always"] / len(R)) + " ; ".join("q > %.1f: used %.3f lost %.4f" % (g, onn[g], loss[g]) for g in Q))
    # harm 2: real background at 2..9 s from the event, same windows, same core count
    a, b = C[..., 0].astype(float), C[..., 1].astype(float); ok = (a >= NUM) & (b >= NUM); l = .495; pp = pval(a, b, l, l); qq = np.maximum(a, b) / np.maximum(np.minimum(a, b), 1); c = (a + b) / .99; K, WW = core[:, None], W[:, None]; ch = ok & (lfa(K, c * WW, WW) <= -5); dead = ch & (lfa(K, np.maximum(a, b) / l * WW, WW) > -5); T = ch.sum()
    print("   real background windows %d: always lost %.3f %% ; " % (T, 100 * dead.sum() / T) + " ; ".join("q > %.1f: used %.2f %% lost %.3f %%" % (g, 100 * (ch & (pp < P0) & (qq > g)).sum() / T, 100 * (dead & (pp < P0) & (qq > g)).sum() / T) for g in Q))
# use: a step of a factor f, the candidate on the high side, W = 1 ms; chance that a Poisson fluctuation of the high rate passes 1e-5, over that of a flat background
print("== step in the background, bin 1 ms: passes of the high side's own fluctuations, times those of a flat background; without the rule, and what is left with it")
W = 1e-3
def kmin(lam):
    k = np.arange(1, int(lam + 40 * math.sqrt(lam) + 60)); return k[np.flatnonzero(lfa(k, lam, W) <= -5)[0]]
for Rhi in (300, 1000, 5000, 20000, 100000):
    P1 = poisson.sf(kmin(Rhi * W) - 1, Rhi * W); out = []
    for f in (1.05, 1.1, 1.2, 1.3, 1.5, 2, 3, 10):
        co = (Rhi + Rhi / f) / 2; big = poisson.sf(kmin(co * W) - 1, Rhi * W) / P1; a, b = rng.poisson(Rhi * .495, 4000), rng.poisson(Rhi / f * .495, 4000); on = pval(a, b, .495, .495) < P0; qq = a / np.maximum(b, 1)
        out.append("f %.2f: x%.3g [" % (f, big) + " ".join("%.3g" % (big * (1 - (on & (qq > g)).mean()) + (on & (qq > g)).mean()) for g in Q) + "]")
    print("   high side %6d /s  " % Rhi + " | ".join(out))
print("SIDESTAT_END")
