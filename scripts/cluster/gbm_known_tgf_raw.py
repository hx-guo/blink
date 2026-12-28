"""What the raw BGO TTE holds at the times of known TGFs, found by our search or not.

Works from external times only (published catalogue, on-board triggers), not from our
candidate table, so it is an independent check of the search and of the overflow-pair
veto.  For every TGF it repeats the search statistic on the raw events within a few ms:

* fa_2g_<D>: best nominal rate over windows <= D ms that need both BGOs (the search:
  each group's Poisson tail, the larger one squared, times trials per year);
* fa_1g_<D>: the same with b0 and b1 added into one group;
* the best window of fa_2g_1: start, width, counts per detector, background counts,
  largest same-time-stamp share (the search drops > 0.35), share of one detector
  (dropped > 0.8), overflow events, dead-time share;
* pair_us: start of the best window minus the last overflow pair (b0 and b1 both in
  channel 127 within 1.5 ticks of 2 us) before its end, looked back 10 ms;
  n_pair_1ms counts the pairs in [start - 1 ms, stop];  pair_rate is per second;
* in_gti, and the largest gap between events within 5 ms of the TGF.

Usage: gbm_known_tgf_raw.py <list.csv> <out.csv> <part> <nparts> [extra_root]
  list columns: id, met, before_ms, after_ms (the time range in which the TGF is looked for)
"""
import csv
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
from astropy.io import fits
from scipy.stats import poisson

from gbm_features import LEAPS, REF, find

YEAR = 365.25 * 86400
LIMITS_MS = (1.0, 2.0, 5.0, 16.0)
PAIR_TOL = 3e-6


def utc_of(met):
    t = REF + timedelta(seconds=met)
    n = sum(1 for l in LEAPS if t >= datetime.fromisoformat(l).replace(tzinfo=timezone.utc))
    return t - timedelta(seconds=n)


def load(roots, t, unit):
    f = find(roots, t, "glg_tte_%s_%s_%02dz_v" % (unit, t.strftime("%y%m%d"), t.hour))
    if f is None:
        return None
    with fits.open(f) as h:
        tt = np.asarray(h["EVENTS"].data["TIME"], dtype=np.float64)
        pha = np.asarray(h["EVENTS"].data["PHA"], dtype=np.int16)
        gti = [(float(a), float(b)) for a, b in zip(h["GTI"].data["START"], h["GTI"].data["STOP"])]
    o = np.argsort(tt, kind="stable")
    return tt[o], pha[o], gti


def scan(t, g, rate, dmax):
    """Best (fa two groups, i, j) and (fa one group, i, j) over windows [t_i, t_j] <= dmax, >= 8 counts."""
    best2, best1 = (np.inf, -1, -1), (np.inf, -1, -1)
    c1 = np.concatenate([[0], np.cumsum(g)])
    for i in range(len(t)):
        j = np.arange(i + 7, np.searchsorted(t, t[i] + dmax, "left"))
        if not len(j):
            continue
        dur = t[j] - t[i]
        ok = dur > 0
        j, dur = j[ok], dur[ok]
        if not len(j):
            continue
        n1 = c1[j + 1] - c1[i]
        n0 = (j + 1 - i) - n1
        p0, p1 = poisson.sf(n0 - 1, rate[0] * dur), poisson.sf(n1 - 1, rate[1] * dur)
        f2 = np.maximum(p0, p1) ** 2 * YEAR / dur
        f1 = poisson.sf(n0 + n1 - 1, (rate[0] + rate[1]) * dur) * YEAR / dur
        k = int(np.argmin(f2))
        if f2[k] < best2[0]:
            best2 = (float(f2[k]), i, int(j[k]))
        k = int(np.argmin(f1))
        if f1[k] < best1[0]:
            best1 = (float(f1[k]), i, int(j[k]))
    return best2, best1


def measure(row, roots, cache):
    met = float(row["met"])
    lo, hi = met - float(row["before_ms"]) * 1e-3, met + float(row["after_ms"]) * 1e-3
    out = {"id": row["id"], "met": row["met"], "status": "ok"}
    t = utc_of(met)
    key = t.strftime("%Y%m%d%H")
    if cache.get("key") != key:
        cache.clear()
        cache["key"] = key
        for u in ("b0", "b1"):
            try:
                cache[u] = load(roots, t, u)
            except Exception as e:  # a corrupt file is a result here, not a crash
                cache[u] = "corrupt:%s" % type(e).__name__
    d = [cache["b0"], cache["b1"]]
    if any(x is None for x in d):
        return {**out, "status": "no_file"}
    if any(isinstance(x, str) for x in d):
        return {**out, "status": "corrupt"}
    out["in_gti"] = int(all(any(a <= met <= b for a, b in x[2]) for x in d))
    keep = [x[0][(x[1] > 0) & (x[1] < 127)] for x in d]
    ovf = [x[0][x[1] == 127] for x in d]
    near = [np.searchsorted(ovf[1], ovf[0] - PAIR_TOL), np.searchsorted(ovf[1], ovf[0] + PAIR_TOL, "right")]
    pairs = ovf[0][near[1] > near[0]]
    span = max(d[0][0][-1] - d[0][0][0], 1.0)
    out["pair_rate"] = "%.4f" % (len(pairs) / span)
    allt = np.sort(np.concatenate([x[0][np.searchsorted(x[0], met - 5e-3):np.searchsorted(x[0], met + 5e-3)] for x in d]))
    out["max_gap_us"] = "%.0f" % (1e6 * np.max(np.diff(np.concatenate([[met - 5e-3], allt, [met + 5e-3]]))))
    cnt = lambda x, a, b: int(np.searchsorted(x, b, "right") - np.searchsorted(x, a, "left"))
    rate = [(cnt(k, met - .5, met + .5) - cnt(k, met - 5e-3, met + 5e-3)) / 0.99 for k in keep]
    out["bg0"], out["bg1"] = "%.0f" % rate[0], "%.0f" % rate[1]
    sel = [k[np.searchsorted(k, lo):np.searchsorted(k, hi, "right")] for k in keep]
    tt = np.concatenate(sel)
    g = np.concatenate([np.zeros(len(sel[0]), int), np.ones(len(sel[1]), int)])
    o = np.argsort(tt, kind="stable")
    tt, g = tt[o], g[o]
    if min(rate) <= 0:
        return {**out, "status": "no_background"}
    first = None
    for lim in LIMITS_MS:
        b2, b1 = scan(tt, g, rate, lim * 1e-3)
        first = first or b2
        out["fa_2g_%g" % lim], out["fa_1g_%g" % lim] = "%.3e" % b2[0], "%.3e" % b1[0]
        if lim == LIMITS_MS[-1] and b1[1] >= 0:
            out["w16_ms"] = "%.3f" % (1e3 * (tt[b1[2]] - tt[b1[1]]))
    if first[1] < 0:
        return {**out, "status": "no_window"}
    i, j = first[1], first[2]
    t0, t1 = tt[i], tt[j]
    w = tt[i:j + 1]
    n1 = int(g[i:j + 1].sum())
    n = j + 1 - i
    _, mult = np.unique(w, return_counts=True)
    nov = sum(cnt(x, t0, t1) for x in ovf)
    k = np.searchsorted(pairs, t1, "right") - 1
    pair = t0 - pairs[k] if k >= 0 and t0 - pairs[k] <= 10e-3 else np.nan
    out.update(best_dt_ms="%.3f" % (1e3 * ((t0 + t1) / 2 - met)), bin_us="%.1f" % (1e6 * (t1 - t0)), n0=n - n1, n1=n1,
               bg="%.2f" % (sum(rate) * (t1 - t0)), same_stamp="%.3f" % (mult.max() / n), one_det="%.3f" % (max(n1, n - n1) / n),
               ovf=nov, ovf_1ms=sum(cnt(x, t0 - 1e-3, t1 + 1e-3) for x in ovf),
               dead="%.3f" % (max(n1, n - n1) * 2.6e-6 / (t1 - t0) + nov * 5e-6 / (t1 - t0)),
               pair_us="%.1f" % (1e6 * pair), n_pair_1ms=cnt(pairs, t0 - 1e-3, t1))
    return out


def main(listing, out, part, nparts, extra=None):
    rows = sorted(csv.DictReader(open(listing)), key=lambda r: float(r["met"]))
    part, nparts = int(part), int(nparts)
    rows = rows[len(rows) * part // nparts:len(rows) * (part + 1) // nparts]
    roots = ["/hxmtfs/data/Fermi_GBM"] + ([extra] if extra else [])
    cache = {}
    res = [measure(r, roots, cache) for r in rows]
    cols = ["id", "met", "status", "in_gti", "max_gap_us", "bg0", "bg1", "pair_rate"]
    cols += ["fa_%s_%g" % (k, l) for l in LIMITS_MS for k in ("2g", "1g")]
    cols += ["w16_ms", "best_dt_ms", "bin_us", "n0", "n1", "bg", "same_stamp", "one_det", "ovf", "ovf_1ms", "dead", "pair_us", "n_pair_1ms"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(res)


if __name__ == "__main__":
    main(*sys.argv[1:])
