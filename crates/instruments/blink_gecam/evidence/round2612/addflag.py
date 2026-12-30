"""Adds the column flag_2_12 to the catalogues: events of the candidate window with FLAG 2 or 12 / other odd FLAG values, from the raw files.
usage: py.sh addflag.py <tag> <pilecand csv>[,more]  -> ana/<tag>_<sat>_catalog_flag.csv.gz (columns flag_2_12 = 1/0, flags = value:count of odd values)
No event is removed; only the rows that pilecand.py found with an odd FLAG are read again."""
import collections, csv, glob, gzip, os, sys
import numpy as np
from astropy.io import fits
from gev import EPOCH
from pile2 import A, times
from pilecand import met, pos
tag = sys.argv[1]; M = {}
for p in sys.argv[2].split(","):
    for r in csv.DictReader(open(p)): 
        if r["sat"] != "c" or "_c" in p: M[(r["sat"], r["start"])] = r
def flags(s, r, m):
    if int(m["odd_flag_in_window"]) == 0: return {}
    y = r["start"]; a, b = met(y, EPOCH[s]), met(r["stop"], EPOCH[s]); c = collections.Counter()
    f, = glob.glob(A["gecam-" + s] % (y[:4], y[5:7], y[8:10]) + "GRD_*/" + m["file"])
    with fits.open(f, memmap=True) as H:
        for x in H:
            if not x.name.startswith("EVENTS") or x.header["NAXIS2"] < 2: continue
            try: T, F = x.data["TIME"], x.data["FLAG"]
            except TypeError: T, F = times(f, x)
            i, j = pos(T, a - 1e-7, 0), pos(T, b + 1e-7, 1); c.update(np.array(F[i:j]).tolist())
    return {k: v for k, v in c.items() if k not in (0, 10)}
for s in "abc":
    R = list(csv.DictReader(gzip.open("ana/%s_%s_catalog.csv.gz" % (tag, s), "rt"))); n = collections.Counter()
    for r in R:
        m = M.get((s, r["start"])); g = flags(s, r, m) if m and m["file"] != "NOFILE" else None
        r["flag_2_12"] = "" if g is None else int(bool(set(g) & {2, 12})); r["flags"] = "" if g is None else ";".join("%d:%d" % z for z in sorted(g.items())); n[(r["flag_2_12"], ",".join(sorted(map(str, g or {}))))] += 1
    with gzip.open("ana/%s_%s_catalog_flag.csv.gz" % (tag, s), "wt") as o: w = csv.DictWriter(o, list(R[0])); w.writeheader(); w.writerows(R)
    print(tag, s, len(R), dict(n), flush=True)
