"""Readout-board share of known GRBs in 0.4 s windows, plus the same number for quiet times. usage: grb.py"""
import numpy as np
from gev import *
import json, os
EVENTS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "events.json")))  # times are kept out of the code
L = EVENTS["grb_boards"]
for sat, ut, dur in L:
    try: ev = window(sat, ut, -12, dur+2)
    except Exception as e: print(sat, ut, "ERR", repr(e)); continue
    if ev is None: print(sat, ut, "no data"); continue
    t, g = ev["t"], boards(sat, ev["det"]); n = g.max()+1
    m = (t < -1.0); L0 = 11.0
    if m.sum() < 100: print(sat, ut, "no pre-burst background", len(t)); continue
    bg = np.bincount(g[m], minlength=n)/L0
    sh = []
    for a in np.arange(0, dur, .4):
        c = np.bincount(g[(t >= a) & (t < a+.4)], minlength=n)-bg*.4
        if c.sum() > 5*np.sqrt(bg.sum()*.4): sh.append(c.max()/c.sum())
    print(sat, ut, "rate %.0f/s, windows with excess %d, brightest-board share min/median/max" % (bg.sum(), len(sh)), np.round([min(sh), np.median(sh), max(sh)], 3) if sh else "")
