"""Do the rows of impossible radius, which run_v4 did not drop, change any result? For the hours that auditfiles.py finds with them ("raw" in match):
the position of every candidate with a best bin >= 10 us and log10 fa_m <= -2 again from the good rows (nearest within 10 s, linear, as the present reader)
against the recorded one. usage: py.sh poscheck.py <audit csv> <out csv> <processes>"""
import collections, csv, datetime as dt, gzip, math, sys
from multiprocessing import Pool
import numpy as np
from scipy.special import gammaln
from scipy.stats import poisson
from astropy.io import fits
from gevfile import find
from pilecand import met
from gev import EPOCH
V4 = "/scratchfs2/gecam/guohx/team2610/gecam/run_v4/"; YR = 365.25 * 86400
def geo(p):
    a, f = 6378137., 1 / 298.257223563; e2 = f * (2 - f); x, y, z = p; r = math.hypot(x, y); la = math.atan2(z, r * (1 - e2))
    for _ in range(6): n = a / math.sqrt(1 - e2 * math.sin(la) ** 2); h = r / math.cos(la) - n; la = math.atan2(z, r * (1 - e2 * n / (n + h)))
    return math.degrees(math.atan2(y, x)), math.degrees(la), h / 1e3
def pos(T, P, t):
    j = int(np.searchsorted(T, t)); c = [k for k in (j - 1, j) if 0 <= k < len(T)]
    if not c or min(abs(T[k] - t) for k in c) > 10: return None
    if len(c) == 1: return geo(P[c[0]])
    w = (t - T[c[0]]) / (T[c[1]] - T[c[0]]); return geo(P[c[0]] * (1 - w) + P[c[1]] * w)
def lfa(k, lam):
    p = poisson.logsf(k - 1, lam)
    return p if np.isfinite(p) else k * math.log(lam) - lam - gammaln(k + 1)
def day(a):
    (inst, d), hh = a; s = inst[-1]; out = []; n = 0; D = {}
    for h in hh:
        with fits.open(find(s, "p", dt.datetime.strptime(d + h, "%Y%m%d%H"))) as H: q = [x for x in H if x.name.upper() == "ORBIT_ATTITUDE"][0].data; P = np.array([q[k] for k in ("X_WGS84", "Y_WGS84", "Z_WGS84")], float).T; T = np.array(q["TIME"], float)
        r = np.sqrt((P ** 2).sum(1)); ok = (r >= 6478137.) & (r <= 7278137.); T, P = T[ok], P[ok]; o = np.argsort(T, kind="stable"); D[h] = T[o], P[o]
    with gzip.open(V4 + "%s/%s/%s_pool.csv.gz" % (inst, d[:4], d), "rt") as f:
        for r in csv.DictReader(f):
            if r["start"][11:13] not in D or float(r["bin_us"]) < 10 or not r["bg_n_m150"] or float(r["bg_n_m150"]) <= 0 or float(r["bg_live_s"] or 0) <= 0: continue
            W = float(r["bin_us"]) * 1e-6; l = (lfa(float(r["n_core_m150"]), float(r["bg_n_m150"]) / float(r["bg_live_s"]) * W) + math.log(YR / W)) / math.log(10)
            if l > -2: continue
            n += 1; q = pos(*D[r["start"][11:13]], met(r["start"], EPOCH[s])); alt = float(r["alt_km"] or "nan"); g0 = 100 < alt < 900
            if q is None: k = "none now, %s before" % ("good" if g0 else "bad")
            elif not g0: k = "good now, bad before"
            else:
                dla = abs(q[1] - float(r["lat"])); dlo = abs((q[0] - float(r["lon"]) + 180) % 360 - 180); k = "same" if max(dla, dlo) < .01 else "moved"
            out.append((k, l, inst, r["start"], r["lon"], r["lat"], r["alt_km"], *(("%.4f" % x for x in q) if q else ("", "", ""))))
    return n, out
if __name__ == "__main__":
    H = collections.defaultdict(list)
    for r in csv.DictReader(open(sys.argv[1])):
        if r["match"] and "raw" in r["match"]: H[(r["inst"], r["day"])].append(r["hour"]); assert r["src"] == "v4"
    print("days", len(H), "hours", sum(map(len, H.values())), flush=True); C = collections.Counter(); C5 = collections.Counter()
    with open(sys.argv[2], "w") as f, Pool(int(sys.argv[3])) as p:
        w = csv.writer(f); w.writerow("what log10_fa_m inst start lon lat alt lon_new lat_new alt_new".split())
        for n, o in p.imap_unordered(day, sorted(H.items())):
            for x in o:
                C[x[2], x[0]] += 1; C5[x[2], x[0]] += x[1] <= -5
                if x[0] != "same": w.writerow(x)
    for k in sorted(C): print(*k, "candidates", C[k], "of them fa_m <= 1e-5", C5[k])
    print("POSCHECK_END")
