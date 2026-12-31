import csv, gzip, glob, datetime as dt, numpy as np
import exactcpd as X
from gev import find, tables, cut, EPOCH
from pilecand import met
for r in csv.DictReader(open("ana/u2_cpd.csv")):
    if float(r["factor"]) > 1:
        e = EPOCH[r["inst"][-1]]; u = met(r["start"], e); f = find(r["inst"][-1], "c", dt.datetime.strptime(r["start"][:13], "%Y-%m-%dT%H"))
        d = [cut(t, u-1.5, u+1.5)["TIME"] - u for _, t in tables(f) if t is not None]; t = np.sort(np.concatenate(d)); g = np.diff(t); j = np.argsort(-g)[:3]
        gr = [cut(t, u-1.5, u+1.5)["TIME"] - u for _, t in tables(find(r["inst"][-1], "g", dt.datetime.strptime(r["start"][:13], "%Y-%m-%dT%H"))) if t is not None]
        print(r["start"], "factor", r["factor"], "per unit", [len(x) for x in d], "longest blanks", [(round(t[i], 3), round(g[i], 3)) for i in j], "CPD 0.1 s counts", np.histogram(t, np.arange(-1.5, 1.51, .1))[0].tolist(), "GRD in the blank", [sum(int(((x > t[i]) & (x < t[i+1])).sum()) for x in gr) for i in j[:1]])
R = []
for f in glob.glob("ana/u1_b_*_rows.csv.gz"):
    for r in csv.DictReader(gzip.open(f, "rt")):
        if float(r["live_factor"]) > 1.05: R.append({**r, "inst": "gecam-b", "w9": "0"})
print("B candidates with a GRD gap", len(R))
for r in R[::max(len(R)//8, 1)]:
    T = [t for _, t in tables(find("b", "c", dt.datetime.strptime(r["start"][:13], "%Y-%m-%dT%H"))) if t is not None]; y = X.one(T, r); print(y[1], "count", y[4], y[5], "live", y[6], "CPD factor", y[7], "GRD factor", y[11], "env %s -> %.1f" % (r["cpd_env"], float(r["cpd_env"]) * float(y[7])))
