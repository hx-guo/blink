"""Background of the two sides of a candidate, each with its own live time; rules in gecam.md section 13.
With a gap (factor > 1): the higher usable side, never below the combined rate. Without: the same, only if both sides are usable and their cluster counts
differ by more than chance (two-sided binomial p < P0 for the shares of the live time); else nothing changes.
usage: py.sh exactside.py <list: sel.py with LIST and EXACT> <exact.csv> <out.csv> <processes>
out = exact.csv with factor raised to the higher side, and factor_first, live_before, n_before, live_after, n_after, no_side, counted, recorded, p_sides."""
import collections, csv, datetime as dt, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.stats import binom
from astropy.io import fits
from gev import EPOCH, find, window
from exactlive import GUARD, HALF, HEAD, READ, blanks, heads, length, met, minus, pos, times
LIVE, NUM, P0 = .05, 25, 6e-5
def pval(a, b, La, Lb):
    n = a + b; p = La / (La + Lb); return float(min(1, 2 * min(binom.cdf(a, n, p), binom.sf(a - 1, n, p))))
def sides(n, L, first):
    """clusters and live time of the two sides, combined rate of the first correction -> (rate, no_side)"""
    r = [a / b for a, b in zip(n, L) if b >= LIVE and a >= NUM]
    return max(r + [first]), int(not r)
def one(T, G, r):
    s = r["inst"][-1]; m0 = met(r["start"], EPOCH[s]); d = float(r["t0_us"]) * 1e-6; w = float(r["bin_us"]) * 1e-6; t0, t1 = m0 + d, m0 + d + w; lo, hi = t0 - READ, t1 + READ; D = []; lost = set()
    for t in T:
        x = np.array(t[pos(t, lo, 0):pos(t, hi, 1)], float); x.sort()
        if len(x) > 2:
            _, k, n = np.unique(x, return_inverse=True, return_counts=True); z = n[k] >= 3; lost |= set(np.floor(x[z]).tolist()); x = x[~z]
        D.append(x)
    g, _, _ = blanks(heads(np.sort(np.concatenate(D))), lo, hi, t0, t1); C = g + ([(q, q + 1) for q in sorted(lost)] if r["w9"] == "1" else []); L = []
    for a, b in ((t0 - HALF, t0 - GUARD), (t1 + GUARD, t1 + HALF)): L.append(length(minus([(max(a, p), min(b, q)) for p, q in G if min(b, q) > max(a, p)], C)))
    f = float(r["factor"]); rec = float(r["bg_live_s"]); live = rec / f; assert abs(sum(L) - live) < 2e-3 or live <= 1.1e-3, (r["start"], L, live)
    ev = window(s, r["start"], d - HALF - .01, d + w + HALF + .01)["t"]; n = [len(heads(ev[(ev >= a) & (ev <= b)])) for a, b in ((d - HALF, d - GUARD), (d + w + GUARD, d + w + HALF))]
    N = int(r["bg_n_m150"]); c = sum(n); k = N / c if c else 0; first = N / live; rate, no = sides([x * k for x in n], L, first); pv = ""
    if f == 1:   # no gap
        pv = pval(*n, *L) if min(L) >= LIVE and min(x * k for x in n) >= NUM else 1.; no = 0
        if pv >= P0: rate = first
        pv = "%.3g" % pv
    assert rate >= first
    return tuple(r[c] for c in HEAD[:7]), [f * rate / first, f, "%.6f" % L[0], n[0], "%.6f" % L[1], n[1], no, c, N, pv]
def hour(a):
    k, R = a
    f = find(k[0][-1], "g", dt.datetime.strptime(k[1] + k[2], "%Y-%m-%d%H")); out = []; err = []
    with fits.open(f, memmap=True) as H:
        G = sorted((float(x[0]), float(x[1])) for h in H if h.name.startswith("GTI") for x in h.data); T = []
        for x in H:
            if not x.name.startswith("EVENTS") or x.header["NAXIS2"] < 1: continue
            try: T.append(x.data["TIME"])
            except TypeError: T.append(times(f, x)[0])
        for r in R:
            try: out.append(one(T, G, r))
            except Exception as e: err.append((r["inst"], r["start"], repr(e)[:160]))
    return out, err
if __name__ == "__main__":
    W = collections.defaultdict(list); O = {}; bad = 0; OLD = {}; USE = {}; key = lambda r: tuple(r[c] for c in HEAD[:7])
    if os.environ.get("SIDE_FROM"):   # an earlier table: taken over for the same candidate with the same counts and the same first correction
        for r in csv.DictReader(open(os.environ["SIDE_FROM"])):
            if r["factor_first"]: OLD[key(r)] = r
    for r in csv.DictReader(open(sys.argv[1])):
        o = OLD.get(key(r))
        if o and float(o["factor_first"]) == float(r["factor"]) and int(o["recorded"]) == int(r["bg_n_m150"]): USE[key(r)] = o; continue
        W[(r["inst"], r["start"][:10], r["start"][11:13])].append(r)
    print("taken over", len(USE)); print("candidates", sum(map(len, W.values())), "hours", len(W), flush=True)
    with Pool(int(sys.argv[4])) as p:
        for out, err in p.imap_unordered(hour, sorted(W.items())):
            O.update(out); bad += len(err)
            for e in err: print("ERR", e, flush=True)
    N = ["factor_first", "live_before", "n_before", "live_after", "n_after", "no_side", "counted", "recorded", "p_sides"]
    with open(sys.argv[3], "w") as o:
        w = csv.writer(o); w.writerow(HEAD + N)
        for r in csv.DictReader(open(sys.argv[2])):
            if key(r) in USE: o = USE[key(r)]; w.writerow([r[c] if c != "factor" else o[c] for c in HEAD] + [o[c] for c in N]); continue
            y = O.get(key(r)); x = [r[c] for c in HEAD]
            if y: x[HEAD.index("factor")] = repr(float(y[0])) if y[0] > y[1] else r["factor"]
            w.writerow(x + (y[1:] if y else [""] * 9))
    v = list(O.values()); print("without a gap", sum(y[1] == 1 for y in v), "raised", sum(y[1] == 1 and y[0] > 1 for y in v)); print("done", len(v), "errors", bad, "raised", sum(y[0] > y[1] * (1 + 1e-9) for y in v), "raised > 10 %", sum(y[0] > 1.1 * y[1] for y in v), "no side", sum(y[6] for y in v), "count differs", sum(y[7] != y[8] for y in v), "by > 1 %", sum(abs(y[7] - y[8]) > .01 * y[8] for y in v)); sys.exit(bad > 0)
