"""Quick excess scan of SVOM events around cross-mission probe times (output of svom_probe_extract.py).

For each probe with status ok: slide windows of 100/200/300/500/1000 us starting at each
admitted event with |offset| <= 3 ms (the light-travel range for <= 1500 km separations),
Poisson p = P(X >= k | rate * w), trial factor = (6 ms / w) * 5 widths (crude, conservative).

Usage: svom_probe_excess.py <svom_probe_results.csv> <svom_probe_events.csv> [out.csv]
"""
import csv
import sys

import numpy as np
from scipy.stats import poisson

P = {r["probe"]: r for r in csv.DictReader(open(sys.argv[1])) if r["status"] == "ok"}
E = {}
for r in csv.DictReader(open(sys.argv[2])):
    E.setdefault(r["probe"], []).append(float(r["offset_us"]))
out = []
for pid, r in P.items():
    t = np.sort(np.array(E.get(pid, [])))
    rate = float(r["bkg_rate"])
    best = (1.0, 0, 0, 0.0)
    for w in (100, 200, 300, 500, 1000):
        lam = rate * w * 1e-6
        for i, t0 in enumerate(t):
            if abs(t0) > 3000:
                continue
            k = int(np.searchsorted(t, t0 + w, side="right") - i)
            pt = min(1.0, poisson.sf(k - 1, lam) * 6000 / w * 5)
            if pt < best[0]:
                best = (pt, k, w, t0)
    out.append((best[0], pid, r["src"], r["t_ref_utc"], r["dist_km"], r["in_gti"], rate) + best[1:])
out.sort()
for o in out[:20]:
    print("p_trial=%.2e probe=%s %s %s dist=%s gti=%s rate=%.0f k=%d w=%dus t0=%.0fus" % o)
if len(sys.argv) > 3:
    with open(sys.argv[3], "w") as f:
        f.write("p_trial,probe,src,t_ref_utc,dist_km,in_gti,bkg_rate,k,w_us,t0_us\n")
        for o in out:
            f.write("%.3e,%s,%s,%s,%s,%s,%.1f,%d,%d,%.1f\n" % o)
