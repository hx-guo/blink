"""npz packs -> v4 daily layout FITS: python3 unpack.py <pack.npz> <root> <SAT>"""
import sys, os, numpy as np
from astropy.io import fits
z = np.load(sys.argv[1]); root, sat = sys.argv[2:4]; TK = 2.0**22
live = 0.0
for s in z["names"]:
    n, name = s.split(" ", 1); p = f"{root}/{sat}/pipeline/{name}"; os.makedirs(os.path.dirname(p), exist_ok=True)
    t = int(z[f"t0{n}"]) + np.cumsum(z[f"t{n}"].astype(np.int64)); d = z[f"dt{n}"] & 3; y = z[f"dt{n}"] >> 2; em = z[f"emin{n}"].astype(float); g = z[f"gti{n}"]
    live += (~z[f"hot{n}"] & (z[f"rate{n}"] > 0)).sum()
    H = [fits.PrimaryHDU(), fits.BinTableHDU.from_columns([fits.Column("Channel", "I", array=np.arange(1, em.size + 1)), fits.Column("E_MIN", "D", array=em), fits.Column("E_MAX", "D", array=np.append(em[1:], em[-1] * 1.05))], name="EBOUNDS"),
         fits.BinTableHDU.from_columns([fits.Column("START", "D", array=g[:1]), fits.Column("STOP", "D", array=g[1:])], name="GTI")]
    for i in range(4):
        m = d == i; H.append(fits.BinTableHDU.from_columns([fits.Column("TIME", "D", array=t[m] / TK), fits.Column("PI", "I", array=z[f"pi{n}"][m].astype(np.int16)), fits.Column("EVT_TYPE", "B", array=y[m])], name=f"EVENTS{i}"))
    fits.HDUList(H).writeto(p)
    if f"pos{n}" in z.files:
        q = z[f"pos{n}"]; bad = np.full(len(q), np.nan)
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns([fits.Column("TIME", "D", array=q[:, 0])] + [fits.Column(c, "E", array=bad) for c in ("Q1", "Q2", "Q3")] + [fits.Column(c, "E", array=a) for c, a in (("Latitude", q[:, 2]), ("Longitude", q[:, 1]), ("Altitude", q[:, 3]))], name="ORBIT_ATTITUDE")]).writeto(p.replace("_evt_", "_posatt_"))
print(os.path.basename(sys.argv[1]), "files", len(z["names"]), "searchable s", live)
