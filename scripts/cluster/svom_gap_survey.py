"""Full-archive survey of unmarked data gaps inside SVOM/GRM GTI segments (OPEN-QUESTIONS §36).

For every hourly evt file (newest version, as the search picks it) and every GTI segment,
list every interval between consecutive *search-admitted* events (EVT_TYPE==0, ANTI_COIN==0,
25 <= PI < 256, inside GTI -- the same `keep()` + GTI filter as `search.rs`) that is longer
than MIN_GAP.  Also record the gap measured on *all* events of the three EVENTS HDUs, so a
gap that only exists after the channel cut (i.e. a low-rate Poisson gap) can be told apart
from a true dropout (no events of any kind).

Local rate: admitted events in [gap_start - 2 s, gap_start) + (gap_stop, gap_stop + 2 s],
divided by the live part of those two flanks (clamped to the GTI segment).  The quantity
that decides whether a gap is a dropout is mu = rate * length = expected admitted events
in the gap: under Poisson P(gap) = exp(-mu).

Only the chunk span [hour, hour + 1 h) is scanned, like the search.

Usage: svom_gap_survey.py <days_file> <worker_idx> <n_workers> <out_dir>
Output: <out_dir>/gaps_<idx>.csv  (one line per gap) and <out_dir>/segs_<idx>.csv (one line
per GTI segment scanned, for the denominator), plus <out_dir>/done_<idx> when finished.
"""
import datetime as dt
import glob
import os
import sys

import numpy as np
from astropy.io import fits

ROOT = "/gecamfs/SVOM/Archived-DATA/GRM-DATA/L1B/daily"
EPOCH = dt.datetime(2017, 1, 1)
MIN_GAP = 0.010  # s
FLANK = 2.0  # s


def newest(paths):
    best = {}
    for p in paths:
        key = p.rsplit("_v", 1)[0]
        if key not in best or p > best[key]:
            best[key] = p
    return sorted(best.values())


def met(t):
    return (t - EPOCH).total_seconds()


def scan_file(path, gaps_out, segs_out):
    base = os.path.basename(path)
    # svom_grm_evt_YYMMDD_HH_vNN.fits
    stem = base.split("_")
    day, hh = stem[3], stem[4]
    hour = dt.datetime(2000 + int(day[:2]), int(day[2:4]), int(day[4:6]), int(hh))
    span0, span1 = met(hour), met(hour) + 3600.0
    with fits.open(path, memmap=True) as hd:
        gti = np.array([(float(a), float(b)) for a, b in zip(hd["GTI"].data["START"], hd["GTI"].data["STOP"])])
        t_all, t_keep = [], []
        for i in (1, 2, 3):
            d = hd["EVENTS0%d" % i].data
            t = np.asarray(d["TIME"], dtype=np.float64)
            pi = np.asarray(d["PI"])
            keep = (np.asarray(d["EVT_TYPE"]) == 0) & (np.asarray(d["ANTI_COIN"]) == 0) & (pi >= 25) & (pi < 256)
            t_all.append(t)
            t_keep.append(t[keep])
    t_all = np.sort(np.concatenate(t_all))
    t_keep = np.sort(np.concatenate(t_keep))
    for si, (a, b) in enumerate(gti):
        a2, b2 = max(a, span0), min(b, span1)
        if b2 - a2 <= 0:
            continue
        k = t_keep[(t_keep >= a2) & (t_keep <= b2)]
        al = t_all[(t_all >= a2) & (t_all <= b2)]
        segs_out.write("%s,%d,%.6f,%.6f,%d,%d\n" % (base, si, a2, b2 - a2, len(k), len(al)))
        if len(k) < 2:
            continue
        # leading / trailing empty stretches inside the segment are gaps too
        edges = np.concatenate(([a2], k, [b2]))
        dtk = np.diff(edges)
        idx = np.nonzero(dtk > MIN_GAP)[0]
        for j in idx:
            g0, g1 = edges[j], edges[j + 1]
            lo, hi = max(a2, g0 - FLANK), min(b2, g1 + FLANK)
            n_fl = np.count_nonzero((k >= lo) & (k < g0)) + np.count_nonzero((k > g1) & (k <= hi))
            live = (g0 - lo) + (hi - g1)
            rate = n_fl / live if live > 0 else float("nan")
            # gap on all events covering the same stretch
            i0 = np.searchsorted(al, g0, side="right")
            i1 = np.searchsorted(al, g1, side="left")
            n_all_inside = i1 - i0
            if n_all_inside == 0:
                ga0 = al[i0 - 1] if i0 > 0 else a2
                ga1 = al[i1] if i1 < len(al) else b2
                all_len = ga1 - ga0
            else:
                all_len = 0.0
            kind = "lead" if j == 0 else ("trail" if j == len(dtk) - 1 else "inner")
            gaps_out.write(
                "%s,%d,%.6f,%.6f,%.9f,%.3f,%.3f,%d,%.9f,%s,%.6f,%.6f\n"
                % (base, si, a2, b2 - a2, g0, g1 - g0, rate, n_all_inside, all_len, kind, g0 - a2, b2 - g1)
            )


def main():
    days_file, idx, nw, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    days = [l.strip() for l in open(days_file) if l.strip()]
    mine = days[idx::nw]
    os.makedirs(out, exist_ok=True)
    gp = os.path.join(out, "gaps_%03d.csv" % idx)
    sp = os.path.join(out, "segs_%03d.csv" % idx)
    with open(gp, "w") as g, open(sp, "w") as s:
        g.write("file,seg,seg_start,seg_len,gap_start,gap_len,rate_keep,n_all_inside,gap_len_all,kind,from_seg_start,to_seg_stop\n")
        s.write("file,seg,start,len,n_keep,n_all\n")
        for day in mine:
            y, m, d = day.split("-")
            files = newest(glob.glob("%s/%s/%s/%s/grm_evt/svom_grm_evt_*.fits" % (ROOT, y, m, d)))
            for f in files:
                try:
                    scan_file(f, g, s)
                except Exception as e:  # recorded, not silent
                    s.write("%s,ERROR,%s,,,\n" % (os.path.basename(f), str(e).replace(",", ";")))
            g.flush()
            s.flush()
    open(os.path.join(out, "done_%03d" % idx), "w").write("%d days\n" % len(mine))


if __name__ == "__main__":
    main()
