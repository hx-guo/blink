"""Exposure survey of the archived passes of one GRID satellite.

python3 survey.py <GRID-xx> <part> <parts> <out.npz>

Per 10 s bin of every pass: MET, live seconds (GTI minus read-out gaps > 1 s), lon, lat, altitude, AACGM L,
admitted rate, seconds with the calibration pulser on, events on the pulser comb. For GRID-03B also the lag
histogram GRID-04 minus 03B coincidences (10 us bins, +-1 ms) per day.
"""
import glob, os, sys, datetime as dt
import numpy as np, aacgmv2, warnings
from astropy.io import fits
warnings.filterwarnings("ignore")
G = "/gecamfs/Exchange/GSDC/missions/GRID"; REF = dt.datetime(2018, 1, 1)
sat, part, parts, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
PERIOD = 4194.7672 if sat == "GRID-03B" else 8388.68
def vfiles(s, prod, day):
    b = f"{G}/{s}/{prod}/{day}"
    if not os.path.isdir(b): return []
    v = sorted(x for x in os.listdir(b) if os.path.isdir(f"{b}/{x}"))
    return sorted(glob.glob(f"{b}/{v[-1]}/*.fits")) if v else []
def load(p):
    with fits.open(p, memmap=False) as h:
        g = h["GTI"].data; gs, ge = float(g["START"].min()), float(g["STOP"].max()); em = np.asarray(h["EBOUNDS"].data["E_MIN"], float)
        T, D = [], []
        for k in range(4):
            e = h[f"EVENTS{k}"].data; pi = np.asarray(e["PI"], int); ok = (pi >= 1) & (pi < em.size)
            en = np.where(ok, em[np.clip(pi - 1, 0, em.size - 1)], 0); m = (np.asarray(e["EVT_TYPE"]) == 1) & ok & (en >= 30)
            T.append(np.round(np.asarray(e["TIME"], float)[m] * 2**22).astype(np.int64)); D.append(np.full(m.sum(), k, np.int8))
    t = np.concatenate(T); d = np.concatenate(D); o = np.argsort(t, kind="stable"); return gs, ge, t[o], d[o]
days = sorted(x[-10:] for x in glob.glob(f"{G}/{sat}/fits7/20??/??/??"))[part::parts]
rows = []; lag = []; lagday = []; ncl = []; bad = []
for day in days:
    P = [[], [], [], []]
    for f in vfiles(sat, "fits8", day):
        try:
            z = fits.open(f, memmap=False)[1].data
            for i, c in enumerate(("TIME", "Longitude", "Latitude", "Altitude")): P[i].append(np.asarray(z[c], float))
        except Exception as e: bad.append(f"{os.path.basename(f)} {e}")
    P = [np.concatenate(x) if x else np.zeros(0) for x in P]; ok = np.isfinite(P[2]) & np.isfinite(P[1]); P = [x[ok] for x in P]; o = np.argsort(P[0]); P = [x[o] for x in P]
    partner = []
    if sat == "GRID-03B":
        for f in vfiles("GRID-04", "fits7", day):
            try: partner.append(load(f))
            except Exception as e: bad.append(f"{os.path.basename(f)} {e}")
    H = np.zeros(200, int); nc = 0
    for f in vfiles(sat, "fits7", day):
        try: gs, ge, t, d = load(f)
        except Exception as e: bad.append(f"{os.path.basename(f)} {e}"); continue
        if ge <= gs: continue
        edges = np.arange(gs, ge, 10.0); edges = np.append(edges, ge); live = np.diff(edges)
        ts = t / 2.0**22; a = np.concatenate([[gs], ts]); b = np.concatenate([ts, [ge]]); g = b - a > 1
        for x, y in zip(a[g], b[g]): live = live - np.clip(np.minimum(y, edges[1:]) - np.maximum(x, edges[:-1]), 0, None)
        u, i0, c = np.unique(t, return_index=True, return_counts=True); cl = u[c >= 3]
        comb = np.zeros(cl.size, bool)
        if cl.size > 2:
            q = np.diff(cl); k = np.round(q / PERIOD); on = (k >= 1) & (k <= 4) & (np.abs(q - k * PERIOD) <= 1.5)
            comb[1:-1] = on[1:] & on[:-1]
        cs = np.floor(cl[comb] / 2.0**22).astype(int); sec, n = np.unique(cs, return_counts=True); sec = sec[n >= 50]
        pul = np.histogram(sec + 0.5, edges)[0]; npul = np.histogram(cl[comb] / 2.0**22, edges)[0]
        rem = t if sat != "GRID-03B" else np.repeat(u, np.where(c >= 3, 0, c))
        # same-stamp pairs left after the removal, inside and outside pulser seconds
        pair = u[c == 2] / 2.0**22; np2 = np.histogram(pair, edges)[0]; n3 = np.histogram(cl / 2.0**22, edges)[0]
        rate = np.histogram(rem / 2.0**22, edges)[0]; mid = (edges[1:] + edges[:-1]) / 2
        if P[0].size > 1:
            j = np.clip(np.searchsorted(P[0], mid), 1, P[0].size - 1); near = np.minimum(np.abs(P[0][j] - mid), np.abs(P[0][j - 1] - mid)); jj = np.where(np.abs(P[0][j] - mid) < np.abs(P[0][j - 1] - mid), j, j - 1); lon, lat, alt = [np.where(near <= 30, x[jj], np.nan) for x in P[1:]]
        else: lon = lat = alt = np.full(mid.size, np.nan)
        L = np.full(mid.size, np.nan); w = np.isfinite(lat)
        if w.any():
            ml = np.asarray(aacgmv2.convert_latlon_arr(lat[w], lon[w], alt[w] / 1e3, REF + dt.timedelta(seconds=mid[0]), method_code="G2A")[0], float); L[w] = np.where(np.isfinite(ml), 1 / np.cos(np.radians(ml)) ** 2, 1.0)
        rows.append(np.stack([mid, live, lon, lat, alt, L, rate, pul, npul, np2, n3, np.full(mid.size, ge - gs)], 1))
        for gs4, ge4, t4, _ in partner:
            lo, hi = max(gs, gs4) + 1, min(ge, ge4) - 1
            if hi - lo < 60: continue
            c0 = cl[(cl > lo * 2**22) & (cl < hi * 2**22)]; i0 = np.searchsorted(t4, c0 - 4195); i1 = np.searchsorted(t4, c0 + 4195); nc += c0.size
            for m in range(int((i1 - i0).max()) if c0.size else 0):
                s = i0 + m < i1; H += np.histogram((t4[(i0 + m)[s]] - c0[s]) / 4.194304, np.arange(-1000, 1001, 10))[0]
    lag.append(H); lagday.append(day); ncl.append(nc)
    print(day, len(rows), flush=True)
np.savez_compressed(out, rows=np.concatenate(rows) if rows else np.zeros((0, 12)), lag=np.array(lag), lagday=np.array(lagday), ncl=np.array(ncl), days=np.array(days), bad=np.array(bad))
print("DONE", len(days), flush=True)
