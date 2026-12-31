"""Exact background live time of candidates. The rule is in gecam.md section 13 (written before this was run).
usage: py.sh exactlive.py <candidates.csv[.gz]: inst start stop t0_us bin_us bg_live_s w9> <out.csv> <processes>; appends, finished rows are skipped.
out: factor = recorded / exact background live time (1 = no gap), live_exact, gaps found in the background, blanks kept for a TGF's own dead time,
blanks without a rate, factor_det = the same with gaps looked for detector by detector (diagnostic only)."""
import collections, csv, glob, gzip, math, os, sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
import numpy as np
from astropy.io import fits
from gev import EPOCH
from pile2 import A, times
from pilecand import met, pos
E0, SIDE, NMIN, GUARD, OWN, HALF, READ = 1e-9, .1, 10, .005, .05, .5, 1.5
def blanks(t, lo, hi, t0, t1):
    """gaps of the sorted cluster times t inside [lo, hi]: (list, own blanks, undecided)"""
    p = np.r_[lo, t, hi]; g = np.diff(p); out = []; own = und = 0
    # shortest blank that can matter: the needed length falls with the rate, so take the highest rate of any 0.1 s
    top = max(NMIN, int((np.searchsorted(t, t + SIDE, "right") - np.arange(len(t))).max()) if len(t) else 0) / SIDE
    for j in np.flatnonzero(g > min(SIDE, math.log(top / E0) / top) * (1 - 1e-9)):
        a, b = p[j], p[j + 1]; n = []
        if j > 0: n.append(len(t) and np.searchsorted(t, a, "right") - np.searchsorted(t, a - SIDE))
        if j < len(g) - 1: n.append(np.searchsorted(t, b + SIDE, "right") - np.searchsorted(t, b))
        n = [x for x in n if x >= NMIN]
        if not n: und += g[j] > SIDE; continue
        R = min(n) / SIDE
        if R * math.exp(-min(R * g[j], 700)) >= E0: continue
        if t0 - GUARD <= a <= t1 + GUARD and g[j] < OWN: own += 1; continue
        out.append((a, b))
    return out, own, und
def length(I): return sum(b - a for a, b in I)
def minus(I, C):
    for u, v in C: I = [y for a, b in I for y in ((a, min(b, u)), (max(a, v), b)) if y[1] > y[0]]
    return I
def heads(t): return t[np.r_[True, np.diff(t) > 1.5e-7]] if len(t) else t
def one(T, G, r):
    m0 = met(r["start"], EPOCH[r["inst"][-1]]); t0 = m0 + float(r["t0_us"]) * 1e-6; t1 = t0 + float(r["bin_us"]) * 1e-6; lo, hi = t0 - READ, t1 + READ; D = []; lost = set()
    for t in T:
        x = np.array(t[pos(t, lo, 0):pos(t, hi, 1)], float); x.sort()
        if len(x) > 2:
            _, k, n = np.unique(x, return_inverse=True, return_counts=True); z = n[k] >= 3; lost |= set(np.floor(x[z]).tolist()); x = x[~z]
        D.append(x)
    B = [(t0 - HALF, t0 - GUARD), (t1 + GUARD, t1 + HALF)]; I = [(max(a, p), min(b, q)) for a, b in B for p, q in G if min(b, q) > max(a, p)]
    if r["w9"] == "1": I = minus(I, [(s, s + 1) for s in sorted(lost)])
    g, own, und = blanks(heads(np.sort(np.concatenate(D))) if D else np.empty(0), lo, hi, t0, t1); J = minus(I, g); rec = float(r["bg_live_s"]); full = length(I); ex = length(J); cut = full - ex
    live = rec if cut <= 1e-9 else min(rec, max(ex, 1e-3)); assert live <= rec
    s0 = s1 = 0.   # detector by detector
    for x in D:
        n = sum(int(((x >= a) & (x <= b)).sum()) for a, b in I)
        if n: s0 += n / live; s1 += n / min(live, max(length(minus(I, blanks(heads(x), lo, hi, t0, t1)[0])), 1e-3))
    return [r["inst"], r["start"], r["stop"], r["t0_us"], r["bin_us"], r["bg_live_s"], r["w9"], "%.6f" % full, "%.6f" % ex, "1" if live == rec else "%.6f" % (rec / live), sum(length(I) - length(minus(I, [y])) > 1e-9 for y in g), own, und, "%.4f" % (s1 / s0 if s0 else 1)]
def hour(a):
    k, R = a
    try:
        f, = glob.glob(A[k[0]] % tuple(k[1].split("-")) + "GRD_*/" + FILE[k])
        with fits.open(f, memmap=True) as H:
            G = sorted((float(x[0]), float(x[1])) for h in H if h.name.startswith("GTI") for x in h.data); T = []
            for x in H:
                if not x.name.startswith("EVENTS") or x.header["NAXIS2"] < 1: continue
                try: T.append(x.data["TIME"])
                except TypeError: T.append(times(f, x)[0])
            return [one(T, G, r) for r in R], None
    except AssertionError: raise
    except Exception as e: return [], (k, len(R), repr(e)[:100])
def many(L):
    with ThreadPoolExecutor(4) as p: return list(p.map(hour, L))
HEAD = "inst start stop t0_us bin_us bg_live_s w9 live_full live_exact factor gaps own_blanks undecided factor_det".split()
FILE = {(r["inst"], r["day"], r["hour"]): r["file"] for r in csv.DictReader(open("ana/pile0.csv"))}
if __name__ == "__main__":
    o = gzip.open if sys.argv[1].endswith("gz") else open; key = lambda r: tuple(r[c] for c in HEAD[:7]); have = {key(r) for r in csv.DictReader(open(sys.argv[2]))} if os.path.exists(sys.argv[2]) else set()
    W = collections.defaultdict(list); n = 0
    for r in csv.DictReader(o(sys.argv[1], "rt")):
        if key(r) not in have: W[(r["inst"], r["start"][:10], r["start"][11:13])].append(r); n += 1
    K = sorted(W.items()); C = [K[i:i + 8] for i in range(0, len(K), 8)]; print("candidates", n, "hours", len(K), "done before", len(have), flush=True); m = 0
    with open(sys.argv[2], "a") as f, Pool(int(sys.argv[3])) as p:
        w = csv.writer(f)
        if not have: w.writerow(HEAD)
        for Q in p.imap_unordered(many, C):
            for rows, err in Q:
                w.writerows(rows); m += len(rows)
                if err: print("ERR", err, flush=True)
            f.flush()
    print("END", m)
