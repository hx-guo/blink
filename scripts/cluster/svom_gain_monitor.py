"""Gain and dead-time monitor from the on-board calibration source (ANTI_COIN = 1) events.
One hour file every STEP days (args: start end step): per GRD the centroid of the 49-57 keV line (PI 25-33 around the peak, iterated),
its count rate, the admitted rate and the dead-time fraction; also which gain file L1B used."""
import glob, sys, numpy as np, datetime as dt
from astropy.io import fits
A = "/gecamfs/SVOM/Archived-DATA/GRM-DATA/L1B/daily"
R = sys.argv[1:] or ["2024-07-01", "2026-12-28", "10"]
d = dt.date.fromisoformat(R[0]); END = dt.date.fromisoformat(R[1]); STEP = int(R[2])
print("date det ver gainfile line_keV line_err ac1_rate kept_rate dead_frac")
while d < END:
    fs = [f for h in ("06", "07", "08") for f in sorted(glob.glob(f"{A}/{d:%Y/%m/%d}/grm_evt/*_{h}_v*"))[-1:]]
    if fs:
        with fits.open(fs[0], memmap=False) as f:
            eb = f["EBOUNDS"].data; mid = (np.asarray(eb["E_MIN"], float) + np.asarray(eb["E_MAX"], float)) / 2
            live = float(np.sum(f["GTI"].data["STOP"] - f["GTI"].data["START"]))
            for k in (1, 2, 3):
                h = f[f"EVENTS0{k}"]; x = h.data; pi = np.asarray(x["PI"]); ac = np.asarray(x["ANTI_COIN"]) == 1; ty = np.asarray(x["EVT_TYPE"]) == 0
                e = mid[pi[ac & ty & (pi >= 0) & (pi < 256)]]
                b = np.histogram(e, np.arange(30, 90, 1.0))[0]
                c = 30.5 + np.argmax(np.convolve(b, np.ones(3), "same"))
                for _ in range(8):
                    s = e[abs(e - c) < 8]; c = s.mean()
                kept = ty & ~ac & (pi >= 25) & (pi < 256)
                print(d, k, fs[0][-8:-5], h.header.get("CAL_FILE", "")[8:20], "%.2f %.2f %.2f %.0f %.4f" % (c, s.std() / len(s) ** .5, ac.sum() / live, kept.sum() / live, float(np.sum(x["DEAD_TIME"], dtype=float)) * 1e-6 / live), flush=True)
    d += dt.timedelta(STEP)
