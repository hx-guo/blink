"""Fast screen of every hour file for events whose sub-second time is lost (FLAG 2 or 12 and TIME on a whole second), and separately for
events with FLAG 2 or 12 and a normal time, which is something else: every n/50000-th row of three detectors.
A loss normally puts a full second of events (hundreds or more) on one stamp, so a stride of about 100 rows sees it; pile2.py then
reads the hours found, and a sample of the others, in full. usage: py.sh pile0.py <out.csv> <processes>"""
import csv, glob, os, re, sys, collections
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from astropy.io import fits
from pile2 import A
def one(f):
    try:
        with fits.open(f, memmap=True) as H:
            ev = [x for x in H if x.name.startswith("EVENTS") and x.header["NAXIS2"] > 0]; n = h = g = o = 0; G = sum(float(a[1] - a[0]) for x in H if x.name.startswith("GTI") for a in x.data)
            for i in sorted({0, len(ev) // 2, len(ev) - 1} if ev else ()):
                x = ev[i]; k = max(1, x.header["NAXIS2"] // 50000); fl = np.array(x.data["FLAG"][::k]); t = np.array(x.data["TIME"][::k], float); q = (fl == 2) | (fl == 12); w = t % 1 == 0; n += len(fl); h += int((q & w).sum()); g += int((q & ~w).sum()); o += int((~q & (fl != 0) & (fl != 10)).sum())
            return sum(x.header["NAXIS2"] for x in ev), round(G, 1), n, h, g, o, ""
    except Exception as e: return -1, 0, 0, 0, 0, 0, repr(e)[:60].replace(",", ";")
def day(k):
    inst, d = k; best = collections.defaultdict(list); out = []
    for f in glob.glob(A[inst] % tuple(d.split("-")) + "GRD_*/*.fits"):
        m = re.search(r"_evt_\d{6}_(\d\d)\d*_v(\d+)\.fits$", f.lower())
        if m: best[m[1]].append((os.path.getsize(f), int(m[2]), f))
    pick = [(h, max(x[1:] for x in fs if x[0] >= .99 * max(fs)[0])[1], len(fs)) for h, fs in sorted(best.items())]
    with ThreadPoolExecutor(6) as p:
        for (h, f, nv), r in zip(pick, p.map(one, [x[1] for x in pick])): out.append([inst, d, h, os.path.basename(f), nv, *r])
    return out
if __name__ == "__main__":
    K = {tuple(l.split()[:2]) for g in "smlxah" for l in open("tasks_%s.txt" % g)}
    for p in glob.glob("/scratchfs2/gecam/guohx/team2610/gecam/run_v4/*/*/*_hours.json"): b = os.path.basename(p); K.add((p.split("/")[-3], "%s-%s-%s" % (b[:4], b[4:6], b[6:8])))
    print("days", len(K), flush=True); err = hit = tot = 0
    with open(sys.argv[1], "w") as f, Pool(int(sys.argv[2])) as p:
        W = csv.writer(f); W.writerow("inst day hour file n_versions n_events gti_s sampled hits flag_normal_time other_flags error".split())
        for i, r in enumerate(p.imap_unordered(day, sorted(K, key=lambda k: hash(k[1])))):
            W.writerows(r); f.flush(); tot += len(r); err += sum(x[-1] != "" for x in r); hit += sum(x[8] > 0 for x in r)
            if i % 200 == 199: print(i + 1, "days", tot, "hours", hit, "hit", err, "unreadable", flush=True)
    print("END hours", tot, "hit", hit, "unreadable", err)
