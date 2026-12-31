"""Versions of the position file of some hours: rows, span in seconds of the hour, holes, largest difference from the chosen version. usage: py.sh posver.py <sat yyyymmddhh>..."""
import sys, datetime as dt, os, numpy as np
from astropy.io import fits
from gevfile import versions, choose
E = {"a": dt.datetime(2019, 1, 1), "b": dt.datetime(2019, 1, 1), "c": dt.datetime(2021, 1, 1)}
def rd(f, h0):
    with fits.open(f) as H:
        d = [x for x in H if x.name.upper() == "ORBIT_ATTITUDE"][0].data; t = np.array(d["TIME"], float) - h0; P = np.array([d[k] for k in ("X_WGS84", "Y_WGS84", "Z_WGS84")], float).T
    r = np.sqrt((P ** 2).sum(1)); ok = (r > 6478137) & (r < 7278137); return t[ok], P[ok], len(t)
for a in sys.argv[1:]:
    s, k = a[0], a[1:]; hr = dt.datetime.strptime(k, "%Y%m%d%H"); h0 = (hr - E[s]).total_seconds(); V = versions(s, "p", hr); c = choose(V); t0, P0, _ = rd(c, h0); print(s, k)
    for v, size, f in V:
        t, P, n = rd(f, h0); u, i, j = np.intersect1d(np.round(t, 3), np.round(t0, 3), return_indices=True); dif = np.sqrt(((P[i] - P0[j]) ** 2).sum(1)) if len(u) else np.array([np.nan])
        print("  v%02d%s size %d rows %d good %d span %.0f..%.0f repeated stamps %d backwards %d holes > 10 s %d | common %d, max difference %.0f m" % (v, "*" if f == c else " ", size, n, len(t), t.min(), t.max(), len(t) - len(np.unique(t)), (np.diff(t) < 0).sum(), (np.diff(np.unique(t)) > 10).sum(), len(u), dif.max()))
