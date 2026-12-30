"""Catalogue events against time-stamp piles. usage: py.sh pilecand.py <tag> [...]; reads ana/<tag>_<sat>_catalog.csv.gz, writes ana/pilecand_<tag>.csv
in_window: events of one-detector runs >= 3 inside [start, stop]; in_bg: within 0.5 s outside it; bad_second: a run >= 3 in the whole second(s) of the window."""
import csv, datetime as dt, glob, gzip, os, re, sys
import numpy as np
from astropy.io import fits
from pile2 import A
REF = dt.datetime(2019, 1, 1)
def met(iso):
    a, _, b = iso.rstrip("Z").partition("."); return (dt.datetime.strptime(a, "%Y-%m-%dT%H:%M:%S") - REF).total_seconds() + float("0." + (b or "0"))
def pos(T, v, side):
    lo, hi = 0, len(T)
    while lo < hi:
        m = (lo + hi) // 2
        if T[m] < v or (side and T[m] == v): lo = m + 1
        else: hi = m
    return lo
for tag in sys.argv[1:]:
    with open("ana/pilecand_%s.csv" % tag, "w") as o:
        W = csv.writer(o); W.writerow("sat start stop tgf file n_window n_catalog in_window in_bg bad_second max_run".split())
        for s in "abc":
            p = "ana/%s_%s_catalog.csv.gz" % (tag, s)
            if not os.path.exists(p): continue
            R = list(csv.DictReader(gzip.open(p, "rt"))); c = [0, 0, 0, 0, 0]; off = []
            for r in R:
                a, b = met(r["start"]), met(r["stop"]); y = r["start"]; fs = []
                for f in glob.glob(A["gecam-" + s] % (y[:4], y[5:7], y[8:10]) + "GRD_*/*_%s_%s*_v*.fits" % (y[2:10].replace("-", ""), y[11:13])): fs.append((int(re.search(r"_v(\d+)\.fits", f)[1]), f))
                if not fs: c[4] += 1; W.writerow([s, y, r["stop"], r["tgf"], "NOFILE"]); continue
                big = max(os.path.getsize(f) for _, f in fs); f = max(x for x in fs if os.path.getsize(x[1]) >= .99 * big)[1]; nw = iw = ib = bs = mx = 0
                with fits.open(f, memmap=True) as H:
                    for x in H:
                        if not x.name.startswith("EVENTS") or x.header["NAXIS2"] < 2: continue
                        T = x.data["TIME"]; i, j = pos(T, min(a - .5, np.floor(a)), 0), pos(T, max(b + .5, np.floor(b) + 1), 1); t = np.array(T[i:j], float)
                        if not len(t): continue
                        u, n = np.unique(t, return_counts=True); k = n >= 3; q, m = u[k], n[k]; e = 1e-7
                        nw += int(((t >= a - e) & (t <= b + e)).sum()); iw += int(m[(q >= a - e) & (q <= b + e)].sum()); ib += int(m[((q < a - e) & (q >= a - .5)) | ((q > b + e) & (q <= b + .5))].sum())
                        bs += int(m[(np.floor(q) >= np.floor(a)) & (np.floor(q) <= np.floor(b))].sum()); mx = max(mx, int(m.max()) if len(m) else 0)
                W.writerow([s, y, r["stop"], r["tgf"], os.path.basename(f), nw, r["count"], iw, ib, bs, mx]); o.flush()
                c[0] += iw > 0; c[1] += ib > 0; c[2] += bs > 0; c[3] += nw < float(r["count"])
            print(tag, s, "events", len(R), "pile in window", c[0], "in background", c[1], "in the same second", c[2], "| raw count below catalogue count", c[3], "no file", c[4], flush=True)
