import sys, numpy as np, csv
sys.path.insert(0, "/scratchfs2/gecam/guohx/round2612/gecam")
from gev import *
import json, os
EVENTS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "events.json")))  # times are kept out of the code
cat = {r["UT"]: r for r in csv.DictReader(open("/scratchfs2/gecam/guohx/team2610/gecam/gecam_tgf_catalog.csv"))}
missed = EVENTS["missed"]
narrow = EVENTS["no_candidate_or_narrow"]
for tag, l in (("MISSED", missed), ("NARROW", narrow)):
    for ut in l:
        ev = window("b", ut, -0.003, 0.005)
        t = ev["t"]
        # densest 200 us, then the events in it
        lo = np.searchsorted(t, t); hi = np.searchsorted(t, t + 2e-4)
        i = np.argmax(hi - lo); s = slice(i, hi[i]); tt = (t[s] - t[i]) * 1e6
        gaps = np.diff(tt)
        cl = 1 + (gaps > 0.15).sum()
        sizes = np.diff(np.concatenate([[0], np.flatnonzero(gaps > 0.15) + 1, [len(tt)]]))
        c = ev["cpd_t"]; nc = ((c >= t[i] - 1e-6) & (c <= t[i] + 2.01e-4)).sum()
        rate = len(t) / 0.008
        k = cat[ut]
        print(tag, ut, "NC %.0f dur %.0f" % (float(k["NetCounts"]), float(k["Duration_us"])), "dens200us n=%d (bg %.1f) clusters150ns=%d sizes=%s t0=%.0fus cpd=%d hard=%.2f lat %s" % (
            len(tt), rate * 2e-4, cl, sorted(sizes, reverse=True)[:8], t[i] * 1e6, nc, (ev["kev"][s] > 200).mean(), k["Latitude_deg"][:6]))
        if tag == "MISSED":
            print("    t(us):", " ".join("%.2f" % x for x in tt))
            print("    det  :", " ".join("%d" % x for x in ev["det"][s]))
