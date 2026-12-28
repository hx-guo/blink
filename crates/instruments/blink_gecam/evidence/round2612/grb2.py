"""Per-detector excess of bright GRBs, and the brightest-group share under candidate groupings."""
import numpy as np
from gev import *
L = [("c","2023-03-07T15:44:06.6"),("c","2022-10-09T13:16:59"),("c","2023-08-12T18:58:12"),("c","2024-08-25T15:52:59"),("c","2023-02-04T21:44:27"),("c","2024-02-05T22:13:06"),("c","2023-12-15T09:47:24"),("c","2024-06-19T03:49:20"),
     ("b","2021-06-19T23:59:25"),("b","2023-03-07T15:44:06.6"),("b","2021-07-04T19:33:24"),("b","2022-08-10T00:00:00")]
G = {"c": {"board":[[1,2,3,4,5,6],[7,8,9,10,11,12]], "three-way":[[1,4,7,10],[2,5,8,11],[3,6,9,12]], "pairs":[[1,4],[2,5],[3,6],[7,10],[8,11],[9,12]]}, "b": {"board":BOARDS["ab"]}}
for sat, ut in L:
    try: ev = window(sat, ut, -12, 32)
    except Exception as e: print(sat, ut, "ERR", repr(e)); continue
    if ev is None or (ev["t"] < -1).sum() < 1000: print(sat, ut, "no data"); continue
    t, d = ev["t"], ev["det"]; bg = np.bincount(d[t < -1], minlength=26)/11.; S = []
    for a in np.arange(-1, 31.5, .4):
        c = np.bincount(d[(t >= a) & (t < a+.4)], minlength=26)-bg*.4
        if c.sum() > 8*np.sqrt(bg.sum()*.4): S.append(c)
    if not S: print(sat, ut, "no excess, bg %.0f/s" % bg.sum()); continue
    S = np.array(S); tot = S.sum(0); print(sat, ut, "bg %.0f/s windows %d per-det share" % (bg.sum(), len(S)), " ".join("%d:%.2f" % (i, tot[i]/tot.sum()) for i in range(1, 26) if bg[i] > 0))
    for k, gs in G[sat].items():
        sh = np.array([max(c[g].sum() for g in gs)/c.sum() for c in S]); print("     %-10s share median %.2f max %.2f, windows <=0.6: %d/%d" % (k, np.median(sh), sh.max(), (sh <= .6).sum(), len(sh)))
