"""Per-candidate event-level features for Fermi/GBM search candidates.

Reads one day's `*_signals.json`, goes back to the TTE files and measures, for every
candidate, quantities that the candidate table cannot carry:

* counts per group inside the best bin `[start+delay, start+delay+bin_size_best]`
  (reconciled against the search's own `count`: `n_win == count` must hold for the
  vast majority, otherwise the window is wrong and nothing downstream is trusted);
* simultaneity: distinct time stamps, largest same-stamp multiplicity, and `f3` =
  fraction of counts in clusters of >= 3 identical stamps (particle crossing the
  spacecraft lights several detectors at once);
* BGO overflow-channel (PHA 127, > ~40 MeV) events in the bin and in +-1 ms — the
  search's `keep()` drops channel 0 and 127, so these are counted from the raw stream;
* BGO PHA median, and the fraction of BGO counts above channel 64;
* counts in wider windows (+-5 ms, +-50 ms around the bin) against the baseline
  expectation from `detectors.baseline`, to separate millisecond TGFs from longer
  transients (TEB, GRB, SGR, particle precipitation);
* distance in time to the nearest poshist SAA flag (FLAGS bit 1) and a dipole
  magnetic latitude / L value at the spacecraft position.

MET from the ISO strings keeps every fractional digit (truncating to microseconds moves
the bin by up to a bin width) and counts leap seconds by date.

Usage: python gbm_features.py <signals.json> <out.csv> [mirror_root] [extra_root]
"""
import csv
import glob
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
from astropy.io import fits

REF = datetime(2001, 1, 1, tzinfo=timezone.utc)
LEAPS = ("2006-01-01", "2009-01-01", "2012-07-01", "2015-07-01", "2017-01-01")
UNITS = ["n0", "n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8", "n9", "na", "nb", "b0", "b1"]
# IGRF-2015 dipole north pole (geographic), good to a degree or so for 2012-2020
POLE_LAT, POLE_LON = math.radians(80.37), math.radians(-72.62)
RE_KM = 6371.2


def met_of(iso):
    b = iso.rstrip("Z")
    h, _, f = b.partition(".")
    t = datetime.strptime(h, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    n = sum(1 for l in LEAPS if t >= datetime.fromisoformat(l).replace(tzinfo=timezone.utc))
    return (t - REF).total_seconds() + (float("0." + f) if f else 0.0) + n, t


def day_dirs(root, t):
    y, m, d, ymd = t.strftime("%Y"), t.strftime("%m"), t.strftime("%d"), t.strftime("%y%m%d")
    return [f"{root}/{y}/{m}/{d}/current", f"{root}/{y}/{ymd}/tte", f"{root}/{y}/{m}/{ymd}/tte",
            f"{root}/BGO/{y}/{ymd}", f"{root}/poshist"]


def find(roots, t, prefix):
    for root in roots:
        for dd in day_dirs(root, t):
            g = sorted(glob.glob(os.path.join(dd, prefix + "*")))
            if g:
                return g[-1]
    return None


def load_unit(roots, t, unit):
    f = find(roots, t, "glg_tte_%s_%s_%02dz_v" % (unit, t.strftime("%y%m%d"), t.hour))
    if f is None:
        return None
    try:
        with fits.open(f) as h:
            tt = np.asarray(h["EVENTS"].data["TIME"], dtype=np.float64)
            pha = np.asarray(h["EVENTS"].data["PHA"], dtype=np.int16)
    except (KeyError, OSError) as e:  # some NaI files have no EVENTS table: same as a missing file
        print("unreadable, taken as absent:", f, e, file=sys.stderr)
        return None
    o = np.argsort(tt, kind="stable")
    return tt[o], pha[o]


def saa_intervals(roots, t):
    f = find(roots, t, "glg_poshist_all_%s_v" % t.strftime("%y%m%d"))
    if f is None:
        return None
    with fits.open(f) as h:
        d = h[1].data
        st = np.asarray(d["SCLK_UTC"], dtype=np.float64)
        flag = (np.asarray(d["FLAGS"]).astype(int) & 2) > 0
    edges = np.flatnonzero(np.diff(flag.astype(int)) != 0)
    return st, flag, st[edges]


def mag(lat, lon, alt_m):
    la, lo = math.radians(lat), math.radians(lon)
    s = (math.sin(la) * math.sin(POLE_LAT)
         + math.cos(la) * math.cos(POLE_LAT) * math.cos(lo - POLE_LON))
    mlat = math.degrees(math.asin(max(-1.0, min(1.0, s))))
    r = (RE_KM + alt_m / 1e3) / RE_KM
    c2 = math.cos(math.radians(mlat)) ** 2
    return mlat, r / c2 if c2 > 0 else float("inf")


def main(sig_path, out_path, mirror="/hxmtfs/data/Fermi_GBM", extra=None):
    # GBM_FEATURE_UNITS="b0 b1" for a BGO-only run: counts match the search, a tenth of the memory
    used = os.environ.get("GBM_FEATURE_UNITS", " ".join(UNITS)).split()
    roots = [mirror] + ([extra] if extra else [])
    sigs = json.load(open(sig_path))
    cols = ["start", "peak_met", "fa", "count", "mean", "bin_us", "lat", "lon", "alt_km", "mlat", "L",
            "n_units", "n_win", "n_nai", "n_b0", "n_b1", "n_nai_lit", "n_times", "max_mult", "f3",
            "span_us", "bgo_pha_med", "bgo_hi_frac", "ovf_win", "ovf_1ms",
            "bg_rate", "x5_obs", "x5_exp", "x50_obs", "x50_exp", "saa_dt_s", "in_saa",
            "pair_dt_us", "n_pair10", "pair_rate"]
    rows = []
    by_hour = {}
    for s in sigs:
        m0, t = met_of(s["start"])
        by_hour.setdefault(t.replace(minute=0, second=0, microsecond=0), []).append((s, m0))
    saa = None
    for hour, items in sorted(by_hour.items()):
        if saa is None:
            saa = saa_intervals(roots, hour)
        data = {u: load_unit(roots, hour, u) if u in used else None for u in UNITS}
        # Overflow pairs: b0 and b1 both in the overflow channel (PHA 127, > ~40 MeV)
        # within 2 us of each other — a shower crossing both crystals at once.
        pairs = np.empty(0)
        pair_rate = float("nan")
        if data["b0"] is not None and data["b1"] is not None:
            o0 = data["b0"][0][data["b0"][1] == 127]
            o1 = data["b1"][0][data["b1"][1] == 127]
            if len(o0) and len(o1):
                j = np.clip(np.searchsorted(o1, o0), 1, len(o1) - 1)
                near = np.minimum(np.abs(o1[j] - o0), np.abs(o1[j - 1] - o0))
                pairs = o0[near <= 2e-6]
            span_h = max(data["b0"][0][-1] - data["b0"][0][0], 1.0)
            pair_rate = len(pairs) / span_h
        for s, m0 in items:
            t0 = m0 + s["delay"]
            t1 = t0 + s["bin_size_best"]
            per = {}
            ovf_w = ovf_1 = 0
            win_t, bgo_pha = [], []
            ext5 = ext50 = 0
            for u, d in data.items():
                if d is None:
                    continue
                tt, pha = d
                lo, hi = np.searchsorted(tt, t0, "left"), np.searchsorted(tt, t1, "right")
                p = pha[lo:hi]
                k = (p > 0) & (p < 127)
                per[u] = int(k.sum())
                win_t.append(tt[lo:hi][k])
                if u.startswith("b"):
                    bgo_pha.append(p[k])
                    ovf_w += int((p == 127).sum())
                    a, b = np.searchsorted(tt, t0 - 1e-3, "left"), np.searchsorted(tt, t1 + 1e-3, "right")
                    ovf_1 += int((pha[a:b] == 127).sum())
                for wnd, acc in ((5e-3, 5), (50e-3, 50)):
                    a, b = np.searchsorted(tt, t0 - wnd, "left"), np.searchsorted(tt, t1 + wnd, "right")
                    pp = pha[a:b]
                    n = int(((pp > 0) & (pp < 127)).sum())
                    if acc == 5:
                        ext5 += n
                    else:
                        ext50 += n
            tw = np.sort(np.concatenate(win_t)) if win_t else np.empty(0)
            if len(tw):
                _, mult = np.unique(tw, return_counts=True)
                n_times, max_mult = len(mult), int(mult.max())
                f3 = float(mult[mult >= 3].sum()) / len(tw)
                span = (tw[-1] - tw[0]) * 1e6
            else:
                n_times = max_mult = 0
                f3 = span = float("nan")
            bp = np.concatenate(bgo_pha) if bgo_pha else np.empty(0)
            # last overflow pair at or before the bin end, looked back up to 10 ms
            k = np.searchsorted(pairs, t1, "right") - 1
            pair_dt = (t0 - pairs[k]) * 1e6 if k >= 0 and t0 - pairs[k] <= 10e-3 else float("nan")
            n_pair10 = int(np.searchsorted(pairs, t1, "right") - np.searchsorted(pairs, t0 - 10e-3, "left"))
            det = s.get("detectors") or {}
            base = det.get("baseline") or []
            bsec = det.get("baseline_seconds") or 0
            units_present = [u for u in UNITS if data[u] is not None]
            rate = (sum(base[UNITS.index(u)] for u in units_present) / bsec) if bsec else float("nan")
            w = s["bin_size_best"]
            pos = s["position"]
            mlat, L = mag(pos["latitude"], pos["longitude"], pos["altitude"])
            if saa is not None:
                st, flag, edges = saa
                i = min(max(np.searchsorted(st, t0) - 1, 0), len(flag) - 1)
                in_saa = int(flag[i])
                saa_dt = float(np.min(np.abs(edges - t0))) if len(edges) else float("inf")
            else:
                in_saa, saa_dt = -1, float("nan")
            nai = sum(v for u, v in per.items() if u.startswith("n"))
            rows.append({
                "start": s["start"], "peak_met": "%.7f" % (t0 + w / 2), "fa": "%.4e" % s["false_positive_per_year"],
                "count": s["count"], "mean": "%.4f" % s["mean"], "bin_us": "%.2f" % (w * 1e6),
                "lat": "%.3f" % pos["latitude"], "lon": "%.3f" % pos["longitude"], "alt_km": "%.1f" % (pos["altitude"] / 1e3),
                "mlat": "%.2f" % mlat, "L": "%.3f" % L, "n_units": len(units_present),
                "n_win": int(sum(per.values())), "n_nai": nai, "n_b0": per.get("b0", 0), "n_b1": per.get("b1", 0),
                "n_nai_lit": sum(1 for u, v in per.items() if u.startswith("n") and v > 0),
                "n_times": n_times, "max_mult": max_mult, "f3": "%.4f" % f3, "span_us": "%.2f" % span,
                "bgo_pha_med": float(np.median(bp)) if len(bp) else -1,
                "bgo_hi_frac": "%.4f" % ((bp >= 64).mean() if len(bp) else float("nan")),
                "ovf_win": ovf_w, "ovf_1ms": ovf_1, "bg_rate": "%.1f" % rate,
                "x5_obs": ext5, "x5_exp": "%.2f" % (rate * (w + 10e-3)),
                "x50_obs": ext50, "x50_exp": "%.2f" % (rate * (w + 100e-3)),
                "saa_dt_s": "%.1f" % saa_dt, "in_saa": in_saa,
                "pair_dt_us": "%.1f" % pair_dt, "n_pair10": n_pair10, "pair_rate": "%.4f" % pair_rate,
            })
    with open(out_path + ".tmp", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    os.replace(out_path + ".tmp", out_path)
    ok = sum(1 for r in rows if r["n_win"] == r["count"])
    print("%s: %d candidates, n_win==count for %d" % (sig_path, len(rows), ok))


if __name__ == "__main__":
    main(*sys.argv[1:])
