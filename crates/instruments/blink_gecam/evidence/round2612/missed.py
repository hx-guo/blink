import sys, numpy as np, csv
sys.path.insert(0, "/scratchfs2/gecam/guohx/round2612/gecam")
from gev import *
cat = {r["UT"]: r for r in csv.DictReader(open("/scratchfs2/gecam/guohx/team2610/gecam/gecam_tgf_catalog.csv"))}
missed = ['2021-02-19T17:55:51.967019','2021-04-26T11:11:38.649562','2021-07-13T05:23:50.410014','2021-07-13T05:25:12.931731','2021-07-13T05:25:32.320086']
narrow = ['2021-04-25T22:31:42.346340','2021-06-21T22:38:57.377719','2021-07-21T19:38:54.539192','2021-07-21T20:47:36.299346','2021-07-21T20:47:40.807661','2021-08-01T04:38:29.069441','2021-08-09T05:40:44.260704','2021-09-15T16:47:50.907198','2021-10-05T10:16:04.302001','2021-10-21T15:36:52.734478','2021-12-13T23:34:18.149995','2022-06-15T18:06:04.110702']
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
