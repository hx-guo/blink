"""Where in time do the events stamped on a whole second T belong? Good events of a detector with a pile at T, 50 ms bins
from T-1 to T+2, against detectors without any pile in T-1..T+1 (their share taken from the pile-free seconds).
usage: py.sh pilegap.py <hour file> [...]"""
import sys, collections
from astropy.io import fits
import numpy as np
from pile2 import times
tot = np.zeros((2, 60)); lost = []; W = 0.05
for f in sys.argv[1:]:
    with fits.open(f, memmap=True) as H: D = [times(f, x) for x in H if x.name.startswith("EVENTS") and x.header["NAXIS2"] > 100]
    o = int(min(t[0] for t, _ in D)) - 2; n = int((max(t[-1] for t, _ in D) - o + 4) / W)
    C, P = [], []
    for t, fl in D:
        m = (fl == 2) | (fl == 12); C.append(np.bincount(((t[~m] - o) / W + 1e-6).astype(int), minlength=n)[:n]); P.append(np.bincount((t[m] - o + 1e-6).astype(int), minlength=n // 20 + 1))
    C, P = np.array(C, float), np.array(P, float); bad = P > 0; clean = np.flatnonzero(~bad.any(0) & (C.reshape(len(C), n, 1)[:, :, 0][:, :(n // 20) * 20].reshape(len(C), -1, 20).sum(2).min(0) > 0 if False else ~bad.any(0)))
    S = C[:, :(n // 20) * 20].reshape(len(C), -1, 20).sum(2); clean = [s for s in clean if s < S.shape[1] and S[:, s].min() > 50]; share = S[:, clean].sum(1); k = 0
    for d, s in zip(*np.nonzero(bad)):
        if s < 1 or s + 2 > S.shape[1] - 1: continue
        ref = [i for i in range(len(D)) if not bad[i, s-1:s+2].any()]
        if bad[d, s-1] or bad[d, s+1] or len(ref) < 5 or S[ref, s-1].min() == 0 or S[ref, s+1].min() == 0 or S[d, s-1] == 0: continue
        e = C[ref][:, (s-1)*20:(s+2)*20].sum(0) * share[d] / share[ref].sum(); g = C[d, (s-1)*20:(s+2)*20]; tot += [g, e]; q = (e - g).reshape(3, 20).sum(1); lost.append([P[d, s], *q, e.sum()]); k += 1
        if k <= 4:
            r = (g + .5) / (e + .5); print("  det %2d T=%d piled %d missing in T-1 %.0f, T %.0f, T+1 %.0f; good/expected per 50 ms from T-1:" % (d + 1, s + o, P[d, s], *q), " ".join("%.1f" % v for v in r))
    print(f.split("/")[-1], "isolated detector-seconds used", k, "of", int(bad.sum()), "seconds with any pile", int(bad.any(0).sum()), "of them adjacent seconds in one detector", int((bad[:, 1:] & bad[:, :-1]).sum()), flush=True)
if lost:
    L = np.array(lost); print("TOTAL n", len(L), "piled %.0f missing T-1 %.0f T %.0f T+1 %.0f (stat. error about %.0f)" % (*L[:, :4].sum(0), np.sqrt(L[:, 4].sum() / 3)))
    print("missing/piled per detector-second, percentiles 5 50 95: T-1", np.round(np.percentile(L[:, 1] / L[:, 0], [5, 50, 95]), 2), "T", np.round(np.percentile(L[:, 2] / L[:, 0], [5, 50, 95]), 2), "T+1", np.round(np.percentile(L[:, 3] / L[:, 0], [5, 50, 95]), 2))
    print("good/expected, 50 ms bins from T-1 to T+2:", " ".join("%.2f" % v for v in tot[0] / tot[1]))
