"""Published TGFs against the rule "3 or more events of one detector on one stamp". usage: py.sh pile147.py <tgf csv> <out.csv>
For each TGF, all detectors, the whole seconds around UT +- 1.5 s: every such run (stamp - UT, detector, length, whole second or not), and the
largest number of events on one stamp of one detector within 5 ms of the TGF."""
import csv, datetime as dt, glob, os, re, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from astropy.io import fits
from pile2 import A, times
from pilecand import met, pos
def one(r):
    y = r["UT"]; u = met(y); fs = []
    for f in glob.glob(A["gecam-b"] % (y[:4], y[5:7], y[8:10]) + "GRD_evt/*_%s_%s*_v*.fits" % (y[2:10].replace("-", ""), y[11:13])): fs.append((int(re.search(r"_v(\d+)\.fits", f)[1]), f))
    if not fs: return [y, "NOFILE", "", "", "", "", ""]
    big = max(os.path.getsize(f) for _, f in fs); f = max(x for x in fs if os.path.getsize(x[1]) >= .99 * big)[1]; runs = []; mx = n5 = 0; odd = {}
    with fits.open(f, memmap=True) as H:
        for x in H:
            if not x.name.startswith("EVENTS") or x.header["NAXIS2"] < 2: continue
            try: T, F = x.data["TIME"], x.data["FLAG"]
            except TypeError: T, F = times(f, x)
            i, j = pos(T, np.floor(u - 1.5), 0), pos(T, np.floor(u + 1.5) + 1, 1); t = np.array(T[i:j], float); g = np.array(F[i:j])
            if not len(t): continue
            s, n = np.unique(t, return_counts=True)
            for a, b in zip(s[n >= 3], n[n >= 3]): runs.append((round(a - u, 6), int(x.name[6:]), int(b), bool(a % 1 == 0)))
            k = np.abs(s - u) < .005; mx = max(mx, int(n[k].max()) if k.any() else 0); q = np.abs(t - u) < .005; n5 += int(q.sum())
            for v, c in zip(*np.unique(g[q], return_counts=True)): odd[int(v)] = odd.get(int(v), 0) + int(c)
    near = [x for x in runs if np.floor(x[0] + u) == np.floor(u)]
    return [y, os.path.basename(f), n5, mx, len(runs), len(near), ";".join("%g/%d/%d/%s" % x for x in runs[:20]), ";".join("%d:%d" % z for z in sorted(odd.items()))]
if __name__ == "__main__":
    R = list(csv.DictReader(open(sys.argv[1])))
    with ThreadPoolExecutor(6) as p: O = list(p.map(one, R))
    with open(sys.argv[2], "w") as f: w = csv.writer(f); w.writerow("UT file n_5ms max_on_stamp_5ms runs_within_1.5s runs_in_same_second runs flags_5ms".split()); w.writerows(O)
    v = [o for o in O if o[1] != "NOFILE"]
    print("published", len(R), "with file", len(v), "| any run >= 3 within 1.5 s:", sum(o[4] > 0 for o in v), "| in the same whole second:", sum(o[5] > 0 for o in v), "| max events of one detector on one stamp within 5 ms:", {k: sum(o[3] == k for o in v) for k in sorted({o[3] for o in v})}, "| with FLAG other than 0/10 within 5 ms:", [(o[0], o[7]) for o in v if set(z.split(":")[0] for z in o[7].split(";")) - {"0", "10"}])
