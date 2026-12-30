"""Find hour files whose events pile up on single time stamps, which makes the search quadratic. usage: py.sh pile.py <out.csv>
Every 200th row of two detectors: neighbouring samples with one TIME mean at least 200 events of one detector on one stamp,
impossible with 4 us dead time. Then the exact run lengths are counted. Files without piles are listed with 0."""
import collections, csv, glob, os, re, sys
from multiprocessing import Pool
import numpy as np
from astropy.io import fits
A = {"gecam-a": "/gecamfs/Archived-DATA/GSDC/LEVEL1/daily/%s/%s/%s/GECAM_A/", "gecam-b": "/gecamfs/Archived-DATA/GSDC/LEVEL1/daily/%s/%s/%s/GECAM_B/", "gecam-c": "/gecamfs/hebs/Archived-DATA/GSDC/LEVEL1/daily/%s/%s/%s/"}
def one(k):
    inst, day = k; out = []; best = {}
    for f in glob.glob(A[inst] % tuple(day.split("-")) + "GRD_*/*.fits"):
        m = re.search(r"_\d{6}_(\d\d)\d*_v(\d+)\.fits$", f)
        if m: best.setdefault(m[1], []).append((int(m[2]), f))
    for h, fs in sorted(best.items()):
        big = max(os.path.getsize(f) for _, f in fs); f = max(x for x in fs if os.path.getsize(x[1]) >= .99 * big)[1]
        try:
            with fits.open(f, memmap=True) as H:
                ev = [x for x in H if x.name.startswith("EVENTS")]; n = sum(x.header["NAXIS2"] for x in ev); L = np.array([0])
                for x in [x for x in ev if x.header["NAXIS2"] > 400][:2]:
                    s = np.array(x.data["TIME"][::200], float)
                    if (np.diff(s) == 0).any():
                        t = np.array(x.data["TIME"], float); e = np.r_[0, np.flatnonzero(np.diff(t)) + 1, len(t)]; l = np.diff(e); L = max(L, l[l >= 200], key=lambda v: float((v.astype(float) ** 2).sum()))
            # all detectors pile up together, so the pairs scale with the square of the number of detectors
            out.append([inst, day, h, os.path.basename(f), n, len(L) if L.max() else 0, L.max(), L.sum(), "%.3g" % ((L.astype(float) ** 2).sum() / 2 * len(ev) ** 2)])
        except Exception as e: out.append([inst, day, h, os.path.basename(f), -1, -1, -1, -1, repr(e)[:80]])
    return out
if __name__ == "__main__":
    K = sorted({tuple(l.split()[:2]) for g in "smlxah" for l in open("tasks_%s.txt" % g)}); assert len(K) == 789
    left = lambda k: os.path.exists("run_w1/%s/merged.txt" % k[0]) and k[1].replace("-", "") not in open("run_w1/%s/merged.txt" % k[0]).read()
    K.sort(key=lambda k: not left(k))   # days still to be searched first
    with open(sys.argv[1], "w") as f, Pool(4) as p:
        w = csv.writer(f); w.writerow("inst day hour file n_events n_piles longest_1det events_in_piles_1det pairs_est".split())
        for r in p.imap(one, K): w.writerows(r); f.flush()
    print("days", len(K), "END")
