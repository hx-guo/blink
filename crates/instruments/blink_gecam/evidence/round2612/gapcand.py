"""Catalogue events with a gap in the data that the file GTI does not show, inside the +-1 s used for the background. usage: py.sh gapcand.py <tag> <out.csv>
Four detectors, 50 ms bins over the event +-1 s, inside the file GTI; a bin with under 5 % of the median of the filled bins counts as empty (needs a median >= 20)."""
import csv, glob, gzip, os, re, sys
from multiprocessing import Pool
import numpy as np
from astropy.io import fits
from gev import EPOCH
from pile2 import A, times
from pilecand import met, pos
def one(k):
    s, r = k; y = r["start"]; a, b = met(y, EPOCH[s]), met(r["stop"], EPOCH[s]); fs = [(os.path.getsize(f), int(re.search(r"_v(\d+)\.fits", f)[1]), f) for f in glob.glob(A["gecam-" + s] % (y[:4], y[5:7], y[8:10]) + "GRD_*/*_%s_%s*_v*.fits" % (y[2:10].replace("-", ""), y[11:13]))]
    f = max(x[1:] for x in fs if x[0] >= .99 * max(fs)[0])[1]; m = (a + b) / 2; e = np.arange(m - 1, m + 1.0001, .05); C = np.zeros(len(e) - 1)
    with fits.open(f, memmap=True) as H:
        ev = [x for x in H if x.name.startswith("EVENTS") and x.header["NAXIS2"] > 100]; G = [(float(q[0]), float(q[1])) for x in H if x.name.startswith("GTI") for q in x.data]
        for x in ev[::max(1, len(ev) // 8)]:
            try: T = x.data["TIME"]
            except TypeError: T = times(f, x)[0]
            t = np.array(T[pos(T, m - 1.1, 0):pos(T, m + 1.1, 1)], float); C += np.histogram(t[t % 1 != 0], e)[0]
    on = np.array([any(u <= p and v >= q for u, v in G) for p, q in zip(e[:-1], e[1:])]); md = np.median(C[on & (C > 0)]) if (on & (C > 0)).any() else 0
    return [s, y, r["stop"], r["tgf"], round(md, 1), int(on.sum()), int((on & (C < .05 * md)).sum()) if md >= 20 else -1]
if __name__ == "__main__":
    K = [(s, r) for s in "abc" for r in csv.DictReader(gzip.open("ana/%s_%s_catalog.csv.gz" % (sys.argv[1], s), "rt"))]
    with open(sys.argv[2], "w") as o, Pool(3) as p:
        w = csv.writer(o); w.writerow("sat start stop tgf median_per_50ms bins_in_gti empty_bins".split()); R = []
        for r in p.imap(one, K): w.writerow(r); o.flush(); R.append(r)
    for s in "abc": q = [r for r in R if r[0] == s]; print(s, "events", len(q), "with a gap", sum(r[6] > 0 for r in q), "too few counts to tell", sum(r[6] < 0 for r in q), [r[1:] for r in q if r[6] > 0])
