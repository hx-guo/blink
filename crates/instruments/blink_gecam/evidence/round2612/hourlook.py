"""One hour's GRD file: same-time-stamp groups and the rate second by second. usage: hourlook.py <fits> ..."""
import sys, numpy as np
from astropy.io import fits
for p in sys.argv[1:]:
    tot = None; runs = np.zeros(4, int); mx = 0; n = 0; pairs = 0.; per = []
    with fits.open(p, memmap=True) as h:
        g = [float((y.data["STOP"] - y.data["START"]).sum()) for y in h if y.name == "GTI"][:1]
        for x in h:
            if not (x.name.startswith("EVENTS") and x.data is not None and len(x.data)): continue
            t = np.sort(np.array(x.data["TIME"], dtype="f8")); n += len(t)
            e = np.flatnonzero(np.diff(t) != 0); r = np.diff(np.r_[-1, e, len(t) - 1]); m = int(r.max()); mx = max(mx, m)
            runs += [(r == 2).sum(), ((r > 2) & (r < 10)).sum(), ((r >= 10) & (r < 100)).sum(), (r >= 100).sum()]; pairs += float((r[r > 2].astype(float) ** 2).sum())
            s = np.floor(t).astype("i8"); u, c = np.unique(s, return_counts=True); per.append((u, c)); del t
    u = np.concatenate([a for a, _ in per]); c = np.concatenate([b for _, b in per]); k, i = np.unique(u, return_inverse=True); q = np.bincount(i, c)
    print(p.split("/")[-1], "events", n, "seconds with events", len(k), "max run", mx, "runs 2/3-9/10-99/100+", runs, "pairs %.3g" % pairs)
    print("  rate per s: pct 5,25,50,75,95,99,100:", np.percentile(q, [5, 25, 50, 75, 95, 99, 100]).astype(int), "seconds > 3e5:", int((q > 3e5).sum()), "> 1e6:", int((q > 1e6).sum()), "sum rate^2 %.3g" % (q ** 2).sum(), "GTI s", g, flush=True)
