"""Guided look into SVOM/GRM at times given by other missions (cross-mission probes).

Input: CSV with columns src,t_ref_utc,src_lon,src_lat,... (one row per probe time).
For each probe: SVOM sub-satellite point from the hourly orb file (linear interpolation in
time), great-circle distance to the source sub-satellite point; if <= MAX_KM, read the
hourly evt file (newest version) and write:
  * events.csv : probe id, offset (us, event - t_ref, integer-ns arithmetic), PI, detector,
                 for search-admitted events (EVT_TYPE==0, ANTI_COIN==0, 25<=PI<256, in GTI)
                 within +-10 ms;
  * probes.csv : probe id, t_ref, SVOM lon/lat/alt, distance, in_gti, background rate from
                 [-1.01, -0.01] s and [+0.01, +1.01] s (admitted events / live seconds,
                 live = GTI-clipped), counts in the +-10 ms window, status.
The hour file used is the one named after the hour containing t_ref (as in the search).
MET epoch 2017-01-01T00:00:00 UTC, no leap seconds since (OPEN-QUESTIONS, verified section).

Usage: svom_probe_extract.py <probes.csv> <worker_idx> <n_workers> <out_dir>
"""
import csv
import datetime as dt
import glob
import math
import os
import sys

import numpy as np
from astropy.io import fits

ROOT = "/gecamfs/SVOM/Archived-DATA/GRM-DATA/L1B/daily"
EPOCH = dt.datetime(2017, 1, 1)
MAX_KM = 1500.0
HALF = 0.010
BKG = 1.0
GUARD = 0.010


def parse_utc(s):
    s = s.rstrip("Z")
    whole, _, frac = s.partition(".")
    t = dt.datetime.strptime(whole, "%Y-%m-%dT%H:%M:%S")
    ns = int((frac + "000000000")[:9]) if frac else 0
    return t, ns


def met_ns(t, ns):
    return int((t - EPOCH).total_seconds()) * 1_000_000_000 + ns


def newest(pattern):
    c = sorted(glob.glob(pattern))
    return c[-1] if c else None


def gc_km(lon1, lat1, lon2, lat2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def interp_lon(t, ts, lon):
    # unwrap longitude before interpolating
    u = np.degrees(np.unwrap(np.radians(lon)))
    v = np.interp(t, ts, u)
    return (v + 180.0) % 360.0 - 180.0


def main():
    path, idx, nw, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    rows = list(csv.DictReader(open(path)))
    os.makedirs(out, exist_ok=True)
    pf = open(os.path.join(out, "probes_%03d.csv" % idx), "w")
    ef = open(os.path.join(out, "events_%03d.csv" % idx), "w")
    pf.write("probe,src,t_ref_utc,svom_lon,svom_lat,svom_alt_km,dist_km,in_gti,n_win_admitted,bkg_rate,bkg_live_s,status\n")
    ef.write("probe,offset_us,pi,det\n")
    for pid in range(idx, len(rows), nw):
        r = rows[pid]
        t, ns = parse_utc(r["t_ref_utc"])
        tref_ns = met_ns(t, ns)
        tref = tref_ns / 1e9
        d = t.strftime("%Y/%m/%d")
        stem = t.strftime("%y%m%d_%H")
        orb = newest("%s/%s/orb/svom_orb_%s_v*.fits" % (ROOT, d, stem))
        base = "%d,%s,%s" % (pid, r["src"], r["t_ref_utc"])
        if orb is None:
            pf.write(base + ",,,,,,,,,no_orb\n")
            continue
        with fits.open(orb) as h:
            o = h["ORB"].data
            ts = np.asarray(o["TIME"], float)
            if not (ts[0] <= tref <= ts[-1]):
                pf.write(base + ",,,,,,,,,outside_orb\n")
                continue
            lon = float(interp_lon(tref, ts, np.asarray(o["LON"], float)))
            lat = float(np.interp(tref, ts, np.asarray(o["LAT"], float)))
            alt = float(np.interp(tref, ts, np.asarray(o["ALT"], float)))
        alt_km = alt / 1000.0 if alt > 10000 else alt
        dist = gc_km(lon, lat, float(r["src_lon"]), float(r["src_lat"]))
        pos = "%.4f,%.4f,%.3f,%.1f" % (lon, lat, alt_km, dist)
        if dist > MAX_KM:
            pf.write(base + "," + pos + ",,,,,far\n")
            continue
        evt = newest("%s/%s/grm_evt/svom_grm_evt_%s_v*.fits" % (ROOT, d, stem))
        if evt is None:
            pf.write(base + "," + pos + ",,,,,no_evt\n")
            continue
        with fits.open(evt, memmap=True) as h:
            gti = np.array([(float(a), float(b)) for a, b in zip(h["GTI"].data["START"], h["GTI"].data["STOP"])])
            sel_t, sel_pi, sel_det = [], [], []
            lo, hi = tref - BKG - GUARD, tref + BKG + GUARD
            for det in (1, 2, 3):
                e = h["EVENTS0%d" % det].data
                tt = np.asarray(e["TIME"], float)
                i0, i1 = np.searchsorted(tt, lo), np.searchsorted(tt, hi)
                if i1 <= i0:
                    continue
                sl = slice(i0, i1)
                pi = np.asarray(e["PI"][sl])
                keep = (np.asarray(e["EVT_TYPE"][sl]) == 0) & (np.asarray(e["ANTI_COIN"][sl]) == 0) & (pi >= 25) & (pi < 256)
                sel_t.append(tt[sl][keep])
                sel_pi.append(pi[keep])
                sel_det.append(np.full(keep.sum(), det))
        tt = np.concatenate(sel_t) if sel_t else np.array([])
        pi = np.concatenate(sel_pi) if sel_pi else np.array([])
        de = np.concatenate(sel_det) if sel_det else np.array([])
        ingti = np.zeros(len(tt), bool)
        for a, b in gti:
            ingti |= (tt >= a) & (tt <= b)
        tt, pi, de = tt[ingti], pi[ingti], de[ingti]
        in_gti = bool(any(a <= tref <= b for a, b in gti))

        def live(a0, a1):
            return sum(max(0.0, min(a1, b) - max(a0, a)) for a, b in gti)

        win = np.abs(tt - tref) <= HALF
        side = ((tt >= tref - BKG - GUARD) & (tt < tref - GUARD)) | ((tt > tref + GUARD) & (tt <= tref + BKG + GUARD))
        lv = live(tref - BKG - GUARD, tref - GUARD) + live(tref + GUARD, tref + BKG + GUARD)
        rate = side.sum() / lv if lv > 0 else float("nan")
        pf.write(base + "," + pos + ",%d,%d,%.2f,%.4f,ok\n" % (in_gti, win.sum(), rate, lv))
        for x, p, k in zip(tt[win], pi[win], de[win]):
            # offset in integer ns: whole and fractional seconds kept apart
            w = math.floor(x)
            off_ns = (int(w) * 1_000_000_000 + int(round((x - w) * 1e9))) - tref_ns
            ef.write("%d,%.3f,%d,%d\n" % (pid, off_ns / 1000.0, p, k))
        pf.flush()
        ef.flush()
    open(os.path.join(out, "done_%03d" % idx), "w").write("ok\n")


if __name__ == "__main__":
    main()
