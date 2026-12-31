"""Events around every catalogue candidate, for the study of the GRB rule and of the two-sided background.
usage: py.sh catev.py <tag of exact.sh> <out dir> <processes>; writes parts per satellite, then <out dir>/lc_<sat>.npz and events.csv. Nothing is selected here."""
import csv, glob, gzip, json, os, sys
from multiprocessing import Pool
import numpy as np
from astropy.io import fits
from gev import EPOCH, boards, find, split, window
from pilecand import met
import datetime as dt
OFF = [x for x in range(-9, 10) if abs(x) >= 2]; NB = 2000; H, Gd = .5, .005
def heads(t): return t[np.r_[True, np.diff(t) > 1.5e-7]] if len(t) else t
def cl(t, a, b): return len(heads(t[(t >= a) & (t <= b)]))
def one(a):
    s, r = a
    try:
        ev = window(s, r["start"], -10.8, 10.8)
        if ev is None: return s, r["start"], None
        t = ev["t"]; d = float(r["delay_us"]) * 1e-6; w = float(r["bin_us"]) * 1e-6; nd = 12 if s == "c" else 25; dur = split(r["stop"]); d0 = split(r["start"]); dur = (dur[0] - d0[0]).total_seconds() + dur[1] - d0[1]
        lc = np.zeros((NB, nd), "u2"); i = np.floor((t + 10) / .01).astype(int); ok = (i >= 0) & (i < NB); np.add.at(lc, (i[ok], ev["det"][ok] - 1), 1); cp = np.histogram(ev["cpd_t"], np.linspace(-10, 10, NB + 1))[0].astype("u2")
        hr = d0[0].replace(minute=0, second=0); G = []
        with fits.open(find(s, "g", hr), memmap=True) as f: G = [(float(x[0]), float(x[1])) for h in f if h.name.startswith("GTI") for x in h.data]
        m0 = met(r["start"], EPOCH[s]); W = ((d - H, d - Gd), (d + w + Gd, d + w + H)); L = [sum(max(0, min(b + m0, q) - max(a + m0, p)) for p, q in G) for a, b in W]; n = [cl(t, *x) for x in W]
        ctl = [[cl(t, x[0] + o, x[1] + o) for x in W] for o in OFF]
        g = boards(s, ev["det"]); c0, c1 = -.001, dur + .001; te = (t >= -.1) & (t < .3) & ~((t >= c0) & (t <= c1)); nb = max(g) + 1
        k = lambda m: np.bincount(g[m], minlength=nb).tolist()
        return s, r["start"], dict(lc=lc, cpd=cp, L=L, n=n, ctl=ctl, dur=dur, test=k(te), test_s=.4 - max(0, min(.3, c1) - max(-.1, c0)), before=k((t >= -2) & (t < -.5)), after=k((t >= .5) & (t < 2)), core=k((t >= 0) & (t <= dur)))
    except Exception as e: return s, r["start"], repr(e)[:200]
if __name__ == "__main__":
    T, O, P = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.makedirs(O, exist_ok=True); rd = lambda p: list(csv.DictReader(gzip.open(p, "rt"))); rows = []; bad = 0
    with Pool(P) as p:
        for s in "abc":
            R = rd("ana/%s1_%s_catalog.csv.gz" % (T, s))[:int(os.environ.get("LIMIT", 10**9))]; ww = {r["start"]: r for r in rd("ana/%s1_%s_ww.csv.gz" % (T, s))}; z = {r["start"]: r for r in rd("ana/%s1_%s_ev_0.csv.gz" % (T, s))}; X = {}
            for _, k, y in p.imap_unordered(one, [(s, r) for r in R]):
                if isinstance(y, dict): X[k] = y
                else: bad += 1; print("NO DATA", s, k, y, flush=True)
            K = [r["start"] for r in R if r["start"] in X]
            np.savez_compressed("%s/lc_%s.npz" % (O, s), start=np.array(K), edges=np.linspace(-10, 10, NB + 1), lc=np.array([X[k]["lc"] for k in K]), cpd=np.array([X[k]["cpd"] for k in K]), side_n=np.array([X[k]["n"] for k in K]), side_live=np.array([X[k]["L"] for k in K]), ctl_offset=np.array(OFF), ctl_n=np.array([X[k]["ctl"] for k in K]))
            for i, r in enumerate(R):
                k = r["start"]; y = X.get(k); e = z.get(k, {}); w = ww.get(k)
                rows.append([ "gecam-" + s, k, r["stop"], r["tgf"], "" if not w else w["assoc"] if w["cov"] == "1" else "not_covered", r["log10_fa_m"], r["bin_us"], r["delay_us"], r["n_core_m150"], r["bg_n_m150"], r["bg_live_s"], r["live_factor"], r["lat"], r["lon"], r["nb10"], r["cpd_env"], r["grd_live"], r["cpd_live"], e.get("z", ""), e.get("expected", ""), e.get("share", ""), e.get("gap", ""), int(bool(e) and float(e["z"]) < -5), K.index(k) if y else ""] + ([";".join(map(str, y[c])) for c in ("before", "after", "test", "core")] + ["%.6f" % y["test_s"]] if y else [""] * 5))
            print(s, len(R), "read", len(K), flush=True)
    with open(O + "/events.csv", "w") as f:
        w = csv.writer(f); w.writerow("inst start stop published lightning log10_fa_m bin_us delay_us n_core_m150 bg_n_m150 bg_live_s live_factor lat lon nb10 cpd_env grd_live cpd_live grb_z grb_expected grb_share grb_gap blind_spot lc_index bg_before_by_board bg_after_by_board test_by_board candidate_by_board test_s".split()); w.writerows(rows)
    print("CATEV_END", len(rows), "without data", bad)
