"""Stretches without any event inside the file GTI, for every hour of run_v4 (run_v4 took the file GTI as it is; the present reader cuts such seconds).
usage: py.sh gapscan.py <list: inst day hh file> <out.csv> <processes>
Exact for gaps >= 1 s: one detector is sampled every 0.2 s, rows between two samples >= 1 s apart are read, and what is left is searched again in every
other detector. Events of runs >= 3 on one stamp do not count as data (the reader drops them).
empty_gti = seconds the reader cuts from the GTI (whole seconds without events, two or more in a row); empty_hour = the part inside the hour itself
(as Chunk::coverage clips it); gaps = start:stop of every gap >= 1 s overlapping the GTI (s of the mission clock)."""
import csv, datetime as dt, glob, os, sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
import numpy as np
from astropy.io import fits
from gev import EPOCH
from pile2 import A, times
from pilecand import pos
def find(T, a, b):
    """sub-intervals >= 1 s of (a, b) without an event"""
    i, j = pos(T, a, 1), pos(T, b, 0); n = j - i
    if n <= 0: return [(a, b)]
    k = max(1, int(n * .2 / (b - a))); ix = np.unique(np.r_[np.arange(i, j, k), j - 1]); s = np.array(T[i:j:k], float); s = np.append(s, float(T[j - 1])) if (j - 1 - i) % k else s
    p = np.r_[a, s, b]; q = np.r_[i - 1, ix, j]; out = []
    for m in np.flatnonzero(np.diff(p) >= 1):
        t = np.array(T[q[m] + 1:q[m + 1]], float) if q[m + 1] - q[m] > 1 else np.empty(0); out += [(float(u), float(v)) for u, v in zip(np.r_[p[m], t], np.r_[t, p[m + 1]]) if v - u >= 1]
    r = []   # a pile (run >= 3 on one stamp) is no data: join the gaps on both sides of it
    for u, v in out:
        if r and r[-1][1] == u and u % 1 == 0 and pos(T, u, 1) - pos(T, u, 0) >= 3: r[-1] = (r[-1][0], v)
        else: r.append((u, v))
    return r
def one(k):
    inst, day, hh, name = k
    try:
        f, = glob.glob(A[inst] % tuple(day.split("-")) + "GRD_*/" + name)
        with fits.open(f, memmap=True) as H:
            G = sorted((float(x[0]), float(x[1])) for h in H if h.name.startswith("GTI") for x in h.data); D = []
            for x in H:
                if not x.name.startswith("EVENTS") or x.header["NAXIS2"] < 1: continue
                try: D.append(x.data["TIME"])
                except TypeError: D.append(times(f, x)[0])
            if not G: return [*k, 0, 0, 0, "", "no GTI"]
            D.sort(key=lambda t: -len(t)); D[:0] = [D.pop(len(D) // 2)] if D else []; g = [(G[0][0], G[-1][1])]
            for T in D:
                g = [y for a, b in g for y in find(T, a, b)]
                if not g: break
        h0 = (dt.datetime.strptime(day + hh, "%Y-%m-%d%H") - EPOCH[inst[-1]]).total_seconds(); o = np.floor(G[0][0]); e1 = e2 = 0.
        for a, b in g:
            u = np.floor(a) + 1 if a > G[0][0] else o; v = np.floor(b) if b < G[-1][1] else np.ceil(b)
            if a % 1 == 0 and a > G[0][0] and a in [y for x in g for y in x[1:]]: u = a   # after a pile
            if v - u >= 2:
                for p, q in G: e1 += max(0, min(q, v) - max(p, u)); e2 += max(0, min(q, v, h0 + 3600) - max(p, u, h0))
        keep = [(a, b) for a, b in g if any(q > a and p < b for p, q in G)]
        return [*k, round(sum(q - p for p, q in G), 3), round(e1, 3), round(e2, 3), ";".join("%.4f:%.4f" % x for x in keep), ""]
    except Exception as e: return [*k, 0, 0, 0, "", repr(e)[:80].replace(",", ";")]
def many(K):
    with ThreadPoolExecutor(6) as p: return list(p.map(one, K))
if __name__ == "__main__":
    K = [tuple(l.split()) for l in open(sys.argv[1])]; C = [K[i:i + 12] for i in range(0, len(K), 12)]; n = 0
    have = {tuple(r[:3]) for r in csv.reader(open(sys.argv[2]))} if os.path.exists(sys.argv[2]) else set()
    with open(sys.argv[2], "a") as f, Pool(int(sys.argv[3])) as p:
        w = csv.writer(f)
        if not have: w.writerow("inst day hour file gti_s empty_gti empty_hour gaps error".split())
        for r in p.imap_unordered(many, [[k for k in c if k[:3] not in have] for c in C]):
            w.writerows(r); f.flush(); n += len(r)
            if n % 3000 < 12: print(n, "of", len(K), flush=True)
    print("END", n)
