"""Event-level look at the selected rows and the published TGFs of one satellite, one shard.
Section 19: refit fa_m after dropping full-scale / pile-up channels (PI >= cut) from window and background alike.
GRB rule: Z, brightest readout-board share. usage: ev.py <a|b|c> <tag> <shard> <shards>"""
import csv, gzip, math, sys, zlib
import numpy as np
from gev import *
from scipy.stats import poisson
sat, tag, w, ws = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
YR = 365.25*86400; EDGE = {"a": (368, 420), "b": (368, 420), "c": (400, 440)}[sat]
with gzip.open("ana/%s_%s_selected.csv.gz" % (tag, sat), "rt") as f: rows = list(csv.DictReader(f))
seen = set(); todo = []
for r in rows:
    k = r["tgf"] or r["start"]
    if k not in seen: seen.add(k); todo.append(r)
def heads(t): return t[np.concatenate([[True], np.diff(t) > 1.5e-7])] if len(t) else t
def lfa(t, a, b, lo, hi):
    h = heads(t); c = ((h >= a) & (h <= b)).sum()
    bg = ((h >= a-.5) & (h <= b+.5) & ~((h >= a-.005) & (h <= b+.005))).sum(); lam = max(bg, .5)/(.99+0*(b-a))*(b-a)
    p = poisson.sf(c-1, lam); W = b-a
    return (math.log10(p) if p > 0 else -300)+math.log10(YR/W)
out = gzip.open("ana/%s_%s_ev_%d.csv.gz" % (tag, sat, w), "wt"); W = csv.writer(out)
W.writerow("start tgf log10_fa_m n_core n log_fa0 n_hi1 bg_hi1 log_fa1 n_hi2 bg_hi2 log_fa2 z expected share gap".split())
for i, r in enumerate(todo):
    if i % ws != w: continue
    try: ev = window(sat, r["start"], -2.6, 2.6)
    except Exception as e: print("ERR", r["start"], repr(e)); continue
    if ev is None: print("NOEV", r["start"]); continue
    t, pi = ev["t"], ev["pi"]; a = float(r["delay_us"])*1e-6; b = a+float(r["bin_us"])*1e-6; e = 3e-7
    core = (t >= a-e) & (t <= b+e); bg = (np.abs(t) < .5) & ~core
    x = [r["start"], r["tgf"], r["log10_fa_m"], r["n_core"], core.sum(), "%.2f" % lfa(t, a-e, b+e, 0, 0)]
    for cut in EDGE:
        q = pi >= cut; x += [q[core].sum(), "%.4f" % q[bg].mean(), "%.2f" % lfa(t[~q], a-e, b+e, 0, 0)]
    dur = split(r["stop"]); d0 = split(r["start"]); stop = (dur[0]-d0[0]).total_seconds()+dur[1]-d0[1]
    z, ex, _, sh, gap = grb_z(ev, sat, 0.0, stop)
    W.writerow(x+["%.2f" % z, "%.0f" % ex, "%.3f" % sh, "%.4f" % gap])
print("done", sat, w)
