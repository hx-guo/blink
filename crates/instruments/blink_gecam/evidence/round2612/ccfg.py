"""GECAM-C state per day in its first months, independent of candidates: detectors with data, rates, lowest energy, period of counts within the second.
usage: py.sh ccfg.py <first day> <last day> <processes> <out.csv>; one hour per day with the longest GTI, first 2 million rows per detector."""
import csv, collections, sys
from multiprocessing import Pool
import numpy as np
from astropy.io import fits
from gev import find
import datetime as dt
a, b, P, O = sys.argv[1:5]; H = {}
for r in csv.DictReader(open("ana/pile0.csv")):
    if r["inst"] == "gecam-c" and a <= r["day"] <= b and (r["day"] not in H or float(r["gti_s"]) > float(H[r["day"]]["gti_s"])): H[r["day"]] = r
def one(k):
    d, r = k; f = find("c", "g", dt.datetime.strptime(d + r["hour"], "%Y-%m-%d%H")); out = []
    with fits.open(f, memmap=True) as h:
        e = h["EBOUNDS"].data; lo = np.array(e["E_MIN"], float); hd = h[0].header; key = {x: str(hd.get(x, ""))[:24] for x in ("DATE", "SOFTVER", "CREATOR", "OBS_MODE", "DATAMODE", "CALDBVER", "FILE_VER")}
        for x in h:
            if not x.name.startswith("EVENTS"): continue
            n = x.header["NAXIS2"]
            if n < 1000: out.append([int(x.name[6:]), n]); continue
            q = x.data[:2000000]; q = q[q["EVT_TYPE"] == 1]; t = q["TIME"].astype(float); pi = q["PI"].astype(int); g = q["GAIN_TYPE"]; T = len(np.unique(np.floor(t))); ph = t % 1; A = np.histogram(ph, np.arange(0, 1.00001, .0005))[0]; m = np.median(A); s = np.argsort(-A)[:3]
            en = lo[np.clip(pi, 0, len(lo) - 1)]
            out.append([int(x.name[6:]), n, round(len(t) / max(T, 1)), round(float((g == 0).mean()), 2)] + [round(float(np.percentile(en[g == z], 1)), 1) if (g == z).sum() > 100 else -1 for z in (0, 1)] + [round(float(m), 1), ";".join("%.4f:%d" % (i * .0005, A[i]) for i in s)])
    return d, r["hour"], key, out
if __name__ == "__main__":
    w = csv.writer(open(O, "w")); w.writerow("day hour det rows rate gain0 e1pct_g0 e1pct_g1 phase_median phase_top".split())
    with Pool(int(P)) as p:
        for d, h, key, out in p.imap(one, sorted(H.items())):
            if d == min(H) or d[-2:] == "01": print(d, key)
            w.writerows([d, h] + x + [""] * (8 - len(x)) for x in out); L = [x for x in out if len(x) > 2]
            print(d, h, "det", len(L), "rate", [x[2] for x in L], "E1% g0", [x[4] for x in L][:12], "g1", [x[5] for x in L][:12], "phase", [(x[0], x[7].split(";")[0], x[6]) for x in L if float(x[7].split(";")[0].split(":")[1]) > 2 * max(x[6], 20)], flush=True)
