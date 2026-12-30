"""Catalogue events against time-stamp piles. usage: py.sh pilecand.py <tag> [...]; reads ana/<tag>_<sat>_catalog.csv.gz, writes ana/pilecand_<tag>.csv (<tag>:c = GECAM-C only, ana/pilecand_<tag>_c.csv)
in_window: events of one-detector runs >= 3 inside [start, stop]; in_bg: within 0.5 s outside it; bad_second: a run >= 3 in the whole second(s) of the window."""
import csv, datetime as dt, glob, gzip, os, re, sys
import numpy as np
from astropy.io import fits
from pile2 import A, times
from gev import EPOCH
REF = dt.datetime(2019, 1, 1)
def met(iso, ref=REF):
    a, _, b = iso.rstrip("Z").partition("."); return (dt.datetime.strptime(a, "%Y-%m-%dT%H:%M:%S") - ref).total_seconds() + float("0." + (b or "0"))
def pos(T, v, side):
    lo, hi = 0, len(T)
    while lo < hi:
        m = (lo + hi) // 2
        if T[m] < v or (side and T[m] == v): lo = m + 1
        else: hi = m
    return lo
for tag in (sys.argv[1:] if __name__ == "__main__" else []):
    tag, _, sats = tag.partition(":")
    with open("ana/pilecand_%s.csv" % (tag + ("_" + sats if sats else "")), "w") as o:
        W = csv.writer(o); W.writerow("sat start stop tgf file n_window n_catalog in_window in_bg bad_second max_run odd_flag_in_window".split())
        for s in sats or "abc":
            p = "ana/%s_%s_catalog.csv.gz" % (tag, s)
            if not os.path.exists(p): continue
            R = list(csv.DictReader(gzip.open(p, "rt"))); c = [0, 0, 0, 0, 0, 0]; cut = set()
            for r in R:
                a, b = met(r["start"], EPOCH[s]), met(r["stop"], EPOCH[s]); y = r["start"]; fs = []
                for f in glob.glob(A["gecam-" + s] % (y[:4], y[5:7], y[8:10]) + "GRD_*/*_%s_%s*_v*.fits" % (y[2:10].replace("-", ""), y[11:13])): fs.append((int(re.search(r"_v(\d+)\.fits", f)[1]), f))
                if not fs: c[4] += 1; W.writerow([s, y, r["stop"], r["tgf"], "NOFILE"]); continue
                big = max(os.path.getsize(f) for _, f in fs); f = max(x for x in fs if os.path.getsize(x[1]) >= .99 * big)[1]; nw = iw = ib = bs = mx = fw = 0
                with fits.open(f, memmap=True) as H:
                    for x in H:
                        if not x.name.startswith("EVENTS") or x.header["NAXIS2"] < 2: continue
                        try: T = x.data["TIME"]
                        except TypeError: T = times(f, x)[0]; cut.add(f)   # truncated file: the rows that exist
                        F = x.data["FLAG"] if f not in cut else times(f, x)[1]
                        i, j = pos(T, min(a - .5, np.floor(a)), 0), pos(T, max(b + .5, np.floor(b) + 1), 1); t = np.array(T[i:j], float)
                        if not len(t): continue
                        fg = np.array(F[i:j]); fw += int(((fg != 0) & (fg != 10) & (t >= a - 1e-7) & (t <= b + 1e-7)).sum())
                        u, n = np.unique(t, return_counts=True); k = n >= 3; q, m = u[k], n[k]; e = 1e-7
                        nw += int(((t >= a - e) & (t <= b + e)).sum()); iw += int(m[(q >= a - e) & (q <= b + e)].sum()); ib += int(m[((q < a - e) & (q >= a - .5)) | ((q > b + e) & (q <= b + .5))].sum())
                        bs += int(m[(np.floor(q) >= np.floor(a)) & (np.floor(q) <= np.floor(b))].sum()); mx = max(mx, int(m.max()) if len(m) else 0)
                W.writerow([s, y, r["stop"], r["tgf"], os.path.basename(f), nw, r["count"], iw, ib, bs, mx, fw]); o.flush()
                c[0] += iw > 0; c[1] += ib > 0; c[2] += bs > 0; c[3] += nw < float(r["count"]); c[5] += fw > 0
            print(tag, s, "events", len(R), "pile in window", c[0], "in background", c[1], "in the same second", c[2], "| raw count below catalogue count", c[3], "window has events with FLAG other than 0/10", c[5], "no file", c[4], "truncated files", len(cut), flush=True)
