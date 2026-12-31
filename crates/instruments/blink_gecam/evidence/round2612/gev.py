"""Read short windows of GECAM events by binary search on the memory-mapped tables.

window(sat, utc_iso, lo, hi) -> dict of arrays: t (s, relative to utc), det, pi, gain, plus cpd_t, cpd_det,
n_live, admitted and gain-deduplicated as the search does (EVT_TYPE 1, 40 keV .. ladder top; one high/low gain
pair of one detector within the dead time is one event, the low-gain record is kept). GTI is not applied.
Touches a few pages per table, so it is light even on a 5 GB file.
"""
import datetime as dt
import glob
import os
import re

import numpy as np
from astropy.io import fits

EPOCH = {"a": dt.datetime(2019, 1, 1), "b": dt.datetime(2019, 1, 1), "c": dt.datetime(2021, 1, 1)}
AB = "/gecamfs/Archived-DATA/GSDC/LEVEL1/daily"
C = "/gecamfs/hebs/Archived-DATA/GSDC/LEVEL1/daily"
BOARDS = {"ab": [[1, 9, 11, 14, 16], [2, 6, 13, 20, 25], [3, 7, 12, 18, 23], [4, 15, 17, 19, 22], [5, 8, 10, 21, 24]],
          "c": [[1, 4], [2, 5], [3, 6], [7, 10], [8, 11], [9, 12]]}


def split(iso):
    head, _, frac = iso.rstrip("Z").replace(" ", "T").partition(".")
    return dt.datetime.strptime(head, "%Y-%m-%dT%H:%M:%S"), (float("0." + frac) if frac else 0.0)


def find(sat, kind, hour):
    if sat == "c":
        d, pre = os.path.join(C, hour.strftime("%Y/%m/%d"), {"g": "GRD_EVT", "c": "CPD_EVT"}[kind]), "gc"
    else:
        d = os.path.join(AB, hour.strftime("%Y/%m/%d"), "GECAM_" + sat.upper(), {"g": "GRD_evt", "c": "CPD_evt"}[kind])
        pre = "g" + sat
    # the version rule of the search: a later version that lost data does not count
    v = [(int(re.search(r"_v(\d+)\.fits$", p).group(1)), p) for p in glob.glob(os.path.join(d, "%s%s_evt_%s_%s*_v*.fits" % (pre, kind, hour.strftime("%y%m%d"), hour.strftime("%H"))))]
    if not v:
        return None
    big = max(os.path.getsize(p) for _, p in v)
    return max(x for x in v if os.path.getsize(x[1]) >= .99 * big)[1]


def tables(path):
    with fits.open(path, memmap=True, lazy_load_hdus=True) as h:
        for x in h[1:]:
            if not x.name.startswith("EVENTS"):
                continue
            n = x.header["NAXIS2"]
            if n == 0 or x.header["TFIELDS"] == 0:
                yield int(x.name[6:]), None
                continue
            off = x.fileinfo()["datLoc"]
            yield int(x.name[6:]), np.memmap(path, dtype=x.columns.dtype.newbyteorder(">"), mode="r", offset=off, shape=(n,))


def cut(tab, a, b):
    def bs(v):
        lo, hi = 0, len(tab)
        while lo < hi:
            m = (lo + hi) // 2
            if tab[m]["TIME"] < v:
                lo = m + 1
            else:
                hi = m
        return lo
    return np.array(tab[bs(a):bs(b)])


def ladder(path):
    with fits.open(path, memmap=True, lazy_load_hdus=True) as h:
        d = h["EBOUNDS"].data
        lo, hi = np.array(d["E_MIN"], float), np.array(d["E_MAX"], float)
    n = 1
    while n < len(lo) and abs(lo[n] - hi[n - 1]) <= 1e-4 * hi[n - 1]:
        n += 1
    return int(np.argmax(hi[:n] > 40.0)), n, lo, hi


def timed(r):
    """Without the events that lost their sub-second time: 3 or more of one detector on one stamp (dead time 4 us)."""
    _, k, n = np.unique(r["TIME"], return_inverse=True, return_counts=True)
    return r[n[k] < 3]


def window(sat, iso, lo, hi):
    base, frac = split(iso)
    met0 = (base - EPOCH[sat]).total_seconds()
    out = {k: [] for k in ("t", "det", "pi", "gain", "dead")}
    cpd = {"t": [], "det": []}
    live = set()
    h0 = (base + dt.timedelta(seconds=frac + lo)).replace(minute=0, second=0, microsecond=0)
    h1 = (base + dt.timedelta(seconds=frac + hi)).replace(minute=0, second=0, microsecond=0)
    hours = [h0] + ([h1] if h1 != h0 else [])
    emin = emax = None
    for hour in hours:
        # each hour file runs past the hour; keep only the events of its own hour
        ha = (hour - EPOCH[sat]).total_seconds()
        a, b = max(met0 + frac + lo, ha), min(met0 + frac + hi, ha + 3600.0)
        p = find(sat, "g", hour)
        if p is None:
            continue
        cmin, cmax, emin, emax = ladder(p)
        for det, tab in tables(p):
            if tab is None:
                continue
            live.add(det)
            r = timed(cut(tab, a, b))
            r = r[(r["EVT_TYPE"] == 1) & (r["PI"] >= cmin) & (r["PI"] < cmax)]
            out["t"].append((r["TIME"].astype(float) - met0) - frac)
            out["det"].append(np.full(len(r), det))
            out["pi"].append(r["PI"].astype(int))
            out["gain"].append(r["GAIN_TYPE"].astype(int))
            out["dead"].append(r["DEAD_TIME"].astype(float))
        p = find(sat, "c", hour)
        if p:
            for det, tab in tables(p):
                if tab is None:
                    continue
                r = timed(cut(tab, a, b))
                r = r[r["EVT_TYPE"] == 1]
                cpd["t"].append((r["TIME"].astype(float) - met0) - frac)
                cpd["det"].append(np.full(len(r), det))
    if not out["t"]:
        return None
    ev = {k: np.concatenate(v) for k, v in out.items()}
    o = np.argsort(ev["t"], kind="stable")
    ev = {k: v[o] for k, v in ev.items()}
    drop = np.zeros(len(o), bool)
    for d in np.unique(ev["det"]):
        ix = np.flatnonzero(ev["det"] == d)
        i = 0
        while i < len(ix) - 1:
            a, b = ix[i], ix[i + 1]
            if ev["t"][b] - ev["t"][a] <= ev["dead"][a] * 1e-6 and ev["gain"][a] != ev["gain"][b]:
                drop[a if ev["gain"][a] < ev["gain"][b] else b] = True
                i += 2
            else:
                i += 1
    ev = {k: v[~drop] for k, v in ev.items()}
    ev["cpd_t"] = np.concatenate(cpd["t"]) if cpd["t"] else np.array([])
    ev["cpd_det"] = np.concatenate(cpd["det"]) if cpd["det"] else np.array([])
    ev["live"] = live
    if emin is not None:
        ev["kev"] = np.sqrt(emin[ev["pi"]] * emax[ev["pi"]])
    return ev


def boards(sat, det):
    m = np.full(26, -1)
    for i, b in enumerate(BOARDS["c" if sat == "c" else "ab"]):
        m[b] = i
    return m[det]


def grb_z(ev, sat, start, stop, test=(-0.1, 0.3), bg=((-2.0, -0.5), (0.5, 2.0)), pad=0.001):
    """Same rule as blink_algorithms::extended_emission; times relative to the candidate start."""
    from scipy.stats import norm, poisson
    t, g = ev["t"], boards(sat, ev["det"])
    if len(g) == 0:
        return float("nan"), 0.0, None, float("nan"), float("inf")
    n = max(g) + 1
    gap = 0.0
    nb = np.zeros(n)
    L = 0.0
    for lo, hi in bg:
        m = (t >= start + lo) & (t < start + hi)
        s = np.concatenate([[start + lo], np.sort(t[m]), [start + hi]])
        gap = max(gap, np.diff(s).max())
        nb += np.bincount(g[m], minlength=n)
        L += hi - lo
    c0, c1 = start - pad, stop + pad
    m = (t >= start + test[0]) & (t < start + test[1]) & ~((t >= c0) & (t <= c1))
    nt = np.bincount(g[m], minlength=n)
    tl = (test[1] - test[0]) - max(0.0, min(start + test[1], c1) - max(start + test[0], c0))
    ex = nt - nb / L * tl
    exp = nb.sum() / L * tl
    z = -norm.ppf(max(poisson.sf(nt.sum() - 1, exp), 1e-300))
    return z, exp, ex, ex.max() / max(ex.sum(), 1.0), gap
