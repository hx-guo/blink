#!/usr/bin/env python3
"""Engineering-channel S_rec^eng prediction loader.

Shared by plot_hxmt_vs_gbm.py and plot_hxmt_vs_gecam.py to build the
1-Hz engineering-channel rate trace (C25 model applied to per-second
P/L/W/D counters, summed across 18 detectors).
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.interpolate import RegularGridInterpolator

MET_CORRECTION = 4.0
L_CYC_TO_SEC = 16e-6
BOX_OFFSET = {"A": 0, "B": 6, "C": 12}
BOX_CODE = {"A": "0766", "B": "1009", "C": "1781"}
T_REF = np.datetime64("2017-06-22")

# C25 baseline parameters. Loaded lazily (and cached) on first use so that
# merely *importing* this module — e.g. to reuse BOX_CODE or the loaders for a
# figure that never touches the C25 baseline — does not require the JSON to be
# present. Path is overridable via the C25_JSON env var; regenerate the default
# with scripts/saturation/fit_per_det_25param.py.
_C25_PATH = os.environ.get("C25_JSON", "/tmp/per_det_25param.json")
_C25_CACHE: dict = {}


def _c25():
    if not _C25_CACHE:
        try:
            d = json.loads(Path(_C25_PATH).read_text())
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"C25 baseline params not found at {_C25_PATH}; regenerate with "
                "`python3 scripts/saturation/fit_per_det_25param.py` or set C25_JSON.") from e
        _C25_CACHE.update(
            a_det=np.array(d["a_det"]), alpha=d["alpha"], mu_m=d["mu_m"],
            k_m=d["k_m"], amp0=d["amp0"], mu_t=d["mu_t"], k_t=d["k_t"], c0=d["C0"])
    return _C25_CACHE


def _sigm(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def _c25_baseline(det_global, mlat_abs, t_years):
    p = _c25()
    A = p["a_det"][det_global]
    sm = _sigm((mlat_abs - p["mu_m"]) / p["k_m"])
    st = _sigm((t_years - p["mu_t"]) / p["k_t"])
    g = 1.0 + p["alpha"] * sm
    return A * g * (1.0 - p["amp0"] * g * st) + p["c0"]


LARGE_TO_PHO = 0.3   # fixed L/P used to predict the number of 10-bit Large wraps


def _unwrap_large(pho, large):
    """10-bit Large unwrap with a fixed L/P ratio.

    n_wraps = round((0.3 * PHO - Large_obs) / 1024), clipped at 0.  The
    background L/P is ~0.4 (0.38-0.47 per detector) and burst emission has a
    lower L/P, so 0.3 lies between the two; since each wrap is 1024 counts,
    the prediction only has to land within 512 of the true Large.

    The ratio used to be self-calibrated per window (mean L/P of frames with
    200 < PHO < 2500 and Large < 900, 0.3 if fewer than 20).  That mean is
    dominated by background frames (~0.4) and added one wrap too many at bright
    burst peaks (GRB 260226A), and in GRB 250919A det 13 the selected frames
    had already wrapped (ratio 0.045, one wrap too few).  Over T0-35..+135 s of
    both bursts the fixed 0.3 gives the same wrap count in every detector-frame
    as a two-component form (background ratio on the background part of PHO,
    0.2 on the excess).  It is not universally safe: outside the bursts, 48 of
    ~117,000 detector-frames in those two observations (isolated spikes with
    PHO 2,100-12,400 against a typical ~1,000) differ by one wrap from the
    background-ratio unwrap.
    """
    pho = pho.astype(float); large = large.astype(float)
    predicted = LARGE_TO_PHO * pho
    n_wraps = np.maximum(np.round((predicted - large) / 1024.).astype(int), 0)
    return large + n_wraps * 1024.0


def load_engineering_prediction(date_str, hour_str, trigger_met, before, after,
                                 t_years_const, orbit_path=None,
                                 aacgm_grid="n_below_study/aacgm_grid_2020.npz"):
    """Compute S_rec_eng at 1-Hz cadence summed across 18 detectors.

    Args:
        date_str:  'YYYYMMDD' (e.g., '20260226')
        hour_str:  'HHMMSS' for FITS file lookup (e.g., '100000')
        trigger_met: HXMT MET of T0 (in 'naive' system used by blink)
        before, after: seconds before/after trigger to load
        t_years_const: years since T_REF (constant for short bursts)
        orbit_path: optional path to orbit FITS for MLAT-resolved C25
        aacgm_grid: path to AACGM lookup grid (used only if orbit_path given)

    Returns:
        (t_rel, sci_eng_rate) where t_rel is seconds from trigger and
        sci_eng_rate is in evt/s summed across the 18 detectors.
        Returns (None, None) if no data is found.
    """
    t_lo = trigger_met - before
    t_hi = trigger_met + after

    # Optional MLAT lookup
    mlat_lookup = None
    if orbit_path and Path(orbit_path).exists():
        _grid = np.load(aacgm_grid)
        MLAT_INTERP = RegularGridInterpolator(
            (_grid["lat_grid"], _grid["lon_grid"]), _grid["mlat"],
            bounds_error=False, fill_value=0.0,
        )
        with fits.open(orbit_path) as orb:
            orb_t = orb[1].data["Time"].astype(float)
            orb_lat = orb[1].data["Lat"].astype(float)
            orb_lon = orb[1].data["Lon"].astype(float)
        mlat_lookup = (orb_t, orb_lat, orb_lon, MLAT_INTERP)

    sec_to_total = {}
    for box, code in BOX_CODE.items():
        folder = Path(f"data/1B/{date_str[:4]}/{date_str}/{code}")
        prefix = f"HXMT_1B_{code}_{date_str}T{hour_str}"
        matches = sorted(folder.glob(f"{prefix}*.fits"))
        if not matches:
            print(f"  WARN: no 1B FITS at {folder}/{prefix}*", file=sys.stderr)
            continue
        fe = fits.open(matches[0], memmap=True)
        d = fe["HE_Eng"].data
        offset = d["UTC_Last_Bdc"][0] - d["sTime_Last_Bdc"][0]
        met = d["Time"].astype(float) + offset + MET_CORRECTION
        lc_all = d["Length_Time_Cycle"].astype(float)
        mask = (met >= t_lo) & (met <= t_hi)
        met = met[mask]; lc = lc_all[mask]; L = lc * L_CYC_TO_SEC

        if mlat_lookup is not None:
            orb_t, orb_lat, orb_lon, MLAT_INTERP = mlat_lookup
            lat_at = np.interp(met, orb_t, orb_lat)
            lon_at = np.interp(met, orb_t, orb_lon)
            pts = np.column_stack([lat_at, lon_at])
            mlat_abs = np.abs(MLAT_INTERP(pts))
            mlat_abs = np.where(np.isnan(mlat_abs), 0.0, mlat_abs)
        else:
            mlat_abs = np.zeros_like(met)

        for det_local in range(6):
            det_global = BOX_OFFSET[box] + det_local
            pho = d[f"Cnt_PHODet_{det_global}"].astype(float)[mask]
            wide = d[f"Cnt_CsI_PHODet_{det_global}"].astype(float)[mask]
            large_raw = d[f"Cnt_LargeEvt_{det_global}"].astype(float)[mask]
            dt = d[f"DeadTime_PHODet_{det_global}"].astype(float)[mask]
            large = _unwrap_large(pho, large_raw)
            lf_det = 1.0 - dt / lc
            C_per = _c25_baseline(det_global, mlat_abs, t_years_const)
            sci_eng = (pho - large) * lf_det / L - wide / L - C_per
            for i in range(len(met)):
                key = int(round(met[i]))
                sec_to_total.setdefault(key, 0.0)
                sec_to_total[key] += sci_eng[i]
        fe.close()

    if not sec_to_total:
        return None, None
    secs = np.array(sorted(sec_to_total.keys()))
    rates = np.array([sec_to_total[s] for s in secs])
    t_rel = secs - trigger_met
    return t_rel, rates
