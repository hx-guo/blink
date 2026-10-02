"""Dump the raw BGO (and NaI if present) events around a candidate's best bin, with
detector and PHA, so a population can be looked at event by event.

Usage: python gbm_event_dump.py <feat.csv> <start> [<start> ...]   (window +-2 ms)
"""
import csv
import sys

import numpy as np

import gbm_features as g


def main(feat_csv, *starts):
    rows = {r["start"]: r for r in csv.DictReader(open(feat_csv))}
    roots = ["/hxmtfs/data/Fermi_GBM", "/scratchfs2/gecam/guohx/team2610/gbm/gbm_extra"]
    for s in starts:
        r = rows[s]
        m0, t = g.met_of(s)
        hour = t.replace(minute=0, second=0, microsecond=0)
        pk = float(r["peak_met"])
        w = float(r["bin_us"]) * 1e-6
        t0 = pk - w / 2
        print(f"== {s} fa={r['fa']} count={r['count']} bin={r['bin_us']}us b0={r['n_b0']} b1={r['n_b1']} "
              f"ovf_1ms={r['ovf_1ms']} pha_med={r['bgo_pha_med']}")
        ev = []
        for u in ("b0", "b1"):
            d = g.load_unit(roots, hour, u)
            if d is None:
                continue
            tt, pha = d
            a, b = np.searchsorted(tt, t0 - 2e-3), np.searchsorted(tt, t0 + w + 2e-3)
            ev += [(x, u, int(p)) for x, p in zip(tt[a:b], pha[a:b])]
        ev.sort()
        for x, u, p in ev:
            mark = "*" if t0 <= x <= t0 + w else " "
            print(f"  {mark} {(x - t0) * 1e6:9.1f} us  {u}  pha {p:3d}{'  OVF' if p == 127 else ''}")


if __name__ == "__main__":
    main(*sys.argv[1:])
