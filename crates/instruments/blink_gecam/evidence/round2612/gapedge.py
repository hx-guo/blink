"""What the present reader leaves at the edges of gaps. It cuts whole seconds without events, two or more in a row; the parts of a second at both ends
stay in the live time. usage: py.sh gapedge.py <gap csv> <candgap csv>
For every candidate next to a gap: log10 fa_m with the background live time as recorded, as the reader would give it, and with the exact gap (>= 1 s)."""
import collections, csv, glob, gzip, io, math, sys, tarfile
import numpy as np
from candgap import V4, W1, YR, logsf
from pilecand import met
from gev import EPOCH
G = {(r["inst"], r["day"], r["hour"]): r for r in csv.DictReader(open(sys.argv[1])) if r["gaps"]}; D = collections.defaultdict(dict); E = collections.defaultdict(list)
for r in csv.DictReader(open(sys.argv[2])): D[(r["inst"], r["day"])][(r["start"], r["stop"])] = r["hour"]
for (i, d), S in sorted(D.items()):
    k = (i, d.replace("-", "")); b = None
    if k in W1:
        with tarfile.open(W1[k][0]) as t: b = io.BytesIO(t.extractfile(W1[k][1]).read())
    for r in csv.DictReader(gzip.open(b or glob.glob(V4 + "%s/*/%s_pool.csv.gz" % k)[0], "rt")):
        h = S.get((r["start"], r["stop"]))
        if not h: continue
        a, z = met(r["start"], EPOCH[i[-1]]) - .5, met(r["stop"], EPOCH[i[-1]]) + .5; g = [tuple(map(float, x.split(":"))) for x in G[(i, d, h)]["gaps"].split(";")]; W = float(r["bin_us"]) * 1e-6
        ov = lambda I: sum(max(0., min(z, q) - max(a, p)) for p, q in I); cut = [(math.ceil(p), math.floor(q)) for p, q in g if math.floor(q) - math.ceil(p) >= 2]; l0 = float(r["bg_live_s"])
        f = [float((logsf(np.array([float(r["n_core_m150"])]), np.array([float(r["bg_n_m150"]) / max(x, .01) * W]))[0] + math.log(YR / W)) / math.log(10)) for x in (l0, l0 - ov(cut), l0 - ov(g))]
        E[i].append((r["start"], *f, l0 - ov(cut), l0 - ov(g)))
for i, L in sorted(E.items()):
    F = np.array([x[1:] for x in L]); print(i, "candidates next to a gap", len(L), "| fa_m <= 1e-5: as recorded %d, as the reader gives it %d, exact %d" % tuple((F[:, j] <= -5).sum() for j in range(3)), "| <= 1e-2: %d, %d, %d" % tuple((F[:, j] <= -2).sum() for j in range(3)))
    b = F[:, 4] / np.maximum(F[:, 3], .01); print("   exact / reader live time, percentiles 1 5 25 50:", np.percentile(b, [1, 5, 25, 50]).round(2)); X = [x for x in L if x[2] <= -5 < x[3]]; print("   cross 1e-5 only with the exact gap:", len(X), [(x[0], round(x[2], 1), round(x[3], 1)) for x in X[:15]])
    # as S5 would see it after the hours are searched again: at most one other candidate next to the gap within +-10 s at 1e-2 with the reader's live time
    t = np.array([met(x[0], EPOCH[i[-1]]) for x in L]); o = np.argsort(t); t, F, L = t[o], F[o], [L[j] for j in o]; ref = t[F[:, 1] <= -2]; nb = np.searchsorted(ref, t + 10) - np.searchsorted(ref, t - 10) - (F[:, 1] <= -2)
    Y = [L[j] for j in np.flatnonzero((F[:, 1] <= -5) & (F[:, 2] > -5) & (nb <= 1))]; s = F[:, 1] <= -5; n = 1 + int((np.diff(t[s & (F[:, 2] > -5)]) > 10).sum()) if (s & (F[:, 2] > -5)).any() else 0
    print("   crossing rows form %d groups (10 s); isolated as S5 counts:" % n, len(Y), [(x[0], round(x[2], 1), round(x[3], 1)) for x in Y[:20]])
