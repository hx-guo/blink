"""Catalogue TGFs whose time differs from our candidate by exactly 0.1 s.

GBM TTE has a known fault: an undetected time-word error shifts the events of a stretch of data by
0.10 s (FSSC, "GBM caveats"), and the shifted stretch can last long, without a visible spike or hole
near the TGF.  The published catalogue corrected some of these and has some of its own.  Lists the
catalogue entries that have no candidate within 10 ms but one within 2 ms of +-0.1 s, and says
which of the two times has the WWLLN stroke; prints the completeness with these counted as found,
and how many such pairs chance gives (offsets of +-0.2 .. 0.9 s).

Usage: gbm_tenth_second.py <truth_cat.csv> <truth_ours.csv> <ww.csv> [threshold]
"""
import csv
import sys

import numpy as np


def main(cat, ours, ww, limit="1e-5"):
    limit = float(limit)
    O = list(csv.DictReader(open(ours)))
    W = {r["start"]: r["assoc"] == "1" for r in csv.DictReader(open(ww))}
    t, fa = np.array([float(o["peak"]) for o in O]), np.array([float(o["fa"]) for o in O])
    C = [c for c in csv.DictReader(open(cat)) if c["reachable"] == "1"]
    bgo = np.array([float(c["b0"]) + float(c["b1"]) for c in C])
    sig = np.array([bool(c["our_fa"]) and float(c["our_fa"]) <= limit for c in C])
    found = np.array([c["found"] == "1" for c in C])
    extra, n, who = np.zeros(len(C), bool), {}, {-1: [0, 0, 0], 1: [0, 0, 0]}
    for i, c in enumerate(C):
        if found[i]:
            continue
        for k in [s * j for j in range(1, 10) for s in (-1, 1)]:
            for j in np.where(np.abs(t - float(c["met"]) - 0.1 * k) < 2e-3)[0]:
                n[abs(k)] = n.get(abs(k), 0) + 1
                if abs(k) == 1:
                    extra[i] = fa[j] <= limit
                    found[i] = True
                    who[k][0] += 1
                    who[k][1] += c["wwlln"] == "1"
                    who[k][2] += W[O[j]["start"]]
                    print(f"  {c['id']:15s} ours {1e3*(t[j]-float(c['met'])):+7.1f} ms  fa {fa[j]:.1e}  BGO {bgo[i]:3.0f}  "
                          f"stroke at the catalogue time {c['wwlln']}, at ours {int(W[O[j]['start']])}")
    print("pairs at 0.1 s x k:", dict(sorted(n.items())))
    for k, v in who.items():
        print(f"ours {'early' if k < 0 else 'late'} by 0.1 s: {v[0]}; stroke at the catalogue time {v[1]}, at ours {v[2]}")
    for name, m in (("all", bgo >= 0), ("BGO >= 20", bgo >= 20)):
        a, b = sig[m].sum(), (sig | extra)[m].sum()
        print(f"{name}: significant {a}/{m.sum()} = {100*a/m.sum():.1f}%, with the 0.1 s pairs {b} = {100*b/m.sum():.1f}%; in the pool {100*found[m].mean():.1f}%")


if __name__ == "__main__":
    main(*sys.argv[1:])
