"""Lightning time differences of catalogue events inside and outside the stretches with odd FLAG values. usage: py.sh evoffset.py <pilecand.csv>[,more] <evtime.csv>"""
import csv, collections, sys
import numpy as np
M = {}
for p in sys.argv[1].split(","):
    for r in csv.DictReader(open(p)):
        if r["sat"] != "c" or "_c" in p: M[(r["sat"], r["start"])] = int(r["odd_flag_in_window"]) > 0
T = collections.defaultdict(list); pub = {}
for r in csv.DictReader(open(sys.argv[2])):
    k = (r["sat"], r["start"]); T[k] += [float(r["dt_ms"])] if r["dt_ms"] else []; pub[k] = bool(r["tgf"])
print("events", len(T), "with a flag status", sum(k in M for k in T))
for s in "bc":
    for m in (True, False):
        K = [k for k in T if k[0] == s and M.get(k) is m]; near = [min(T[k], key=abs) for k in K if T[k]]
        if not K: continue
        a = np.array([x for x in near if abs(x) < 5]); al = np.array([x for k in K for x in T[k]]); bg = ((np.abs(al) > 100).sum()) / 2800. * 10
        print("GECAM-%s %s: events %d (published %d), years %s, with strokes %d | nearest within 5 ms: %d (expected by chance %.1f)" % (s, "odd FLAG" if m else "normal  ", len(K), sum(pub[k] for k in K), dict(sorted(collections.Counter(k[1][:4] for k in K).items())), len(near), len(a), bg), "| median %.3f ms, 16-84%% %.3f .. %.3f" % (np.median(a), *np.percentile(a, [16, 84])) if len(a) else "")
        # any other common offset: most populated 10 ms window over +-1.5 s
        if len(al):
            c = np.arange(-1495, 1496, 1.); n = np.array([(np.abs(al - x) < 5).sum() for x in c]); o = np.argsort(-n)[:1]; print("   fullest 10 ms window at %.0f ms: %d strokes; away from zero (|x| > 15 ms) %d at %.0f ms" % (c[o[0]], n[o[0]], n[np.abs(c) > 15].max(), c[np.abs(c) > 15][n[np.abs(c) > 15].argmax()]))
        if m: print("   nearest dt of each (ms):", " ".join("%.2f" % x for x in sorted(near, key=abs)))
