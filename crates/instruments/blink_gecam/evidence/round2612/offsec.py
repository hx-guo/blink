"""Runs of >= 3 events of one detector on one stamp that is not a whole second: what are they? usage: py.sh offsec.py
Per hour: stamps, seconds and detectors affected, how many of the runs are exact copies (same gain, channel and flag), all adjacent rows, local rate."""
import collections, glob, json, os
import numpy as np
from astropy.io import fits
from gev import EPOCH
from pile2 import A
D = collections.defaultdict(list)
for p in glob.glob("ana/pile2_hits_?.jsonl"):
    for l in open(p):
        j = json.loads(l)
        if j["not_whole"]: D[(j["inst"], j["day"], j["hour"])] += [x[0:3] for x in j["not_whole"]]
for (i, d, h), X in sorted(D.items()):
    y = d.split("-"); fs = glob.glob(A[i] % tuple(y) + "GRD_*/*_%s_%s*.fits" % (d[2:].replace("-", ""), h)); f = max(fs, key=lambda f: (os.path.getsize(f), f))
    out = collections.Counter(); secs = set(); rows = []; first = True
    with fits.open(f, memmap=True) as H:
        for det in sorted({x[1] for x in X}):
            t = H["EVENTS%02d" % det]; T = np.array(t.data["TIME"], float); names = [c for c in t.columns.names if c != "TIME"]
            if first: print(i, d, h, os.path.basename(f), "columns", t.columns.names); first = False
            e = np.r_[0, np.flatnonzero(np.diff(T)) + 1, len(T)]; L = np.diff(e); s = T[e[:-1]]; m = (L >= 3) & (s % 1 != 0)
            secs |= set(np.floor(s[m]).astype(int).tolist()); C = {n: np.array(t.data[n]) for n in names}
            srt = bool((np.diff(T) >= 0).all())
            for a, n in list(zip(e[:-1][m], L[m]))[:400]:
                R = [tuple(str(np.ravel(C[k][q]).tolist()) for k in names) for q in range(a, a + n)]; u = len(set(R)); out["n=%d distinct=%d" % (n, u)] += 1; out["pairs of rows repeated" if 2 * u == n else "all distinct" if u == n else "partly repeated"] += 1
                lo, hi = np.searchsorted(T, [s[np.searchsorted(e, a)] - .005, s[np.searchsorted(e, a)] + .005]) if srt else (0, 0); rows.append((hi - lo) / .01)
                if len(rows) <= 3: print("   ", det, repr(float(T[a])), R)
            # doubled times in the neighbourhood: fraction of stamps in the affected seconds with 2 events
            for q in list(sorted(secs))[:2]:
                k = np.floor(s) == q; print("    det", det, "second", q, "stamps", int(k.sum()), "with 1/2/3+ events", int((L[k] == 1).sum()), int((L[k] == 2).sum()), int((L[k] > 2).sum())) if k.any() else None
    print("  == groups", sum(v for k, v in out.items() if k[0] == "n"), "seconds", len(secs), "detectors", len({x[1] for x in X}), dict(out), "local rate per detector 1/s median %.0f max %.0f" % (np.median(rows), max(rows)))
