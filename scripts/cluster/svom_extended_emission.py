"""Extended-emission test (the `blink vet` GRB rule) on SVOM/GRM events, for arbitrary lists.

For each entry (tag,start,stop,delay,bin,count) read the hour file, apply the search admission and
the GTI, and compute the same quantities as blink_algorithms::extended_emission with three GRD
groups, plus the window count for reconciliation with the search, the best-window PI quantiles,
and Z of the same test at random live times (the null).
Usage: ee.py <list.csv> <worker> <nworkers> <outdir> [n_random_per_hour]
"""
import csv, datetime as dt, glob, os, sys, time
import numpy as np
from astropy.io import fits
from scipy.stats import norm, poisson
A = "/gecamfs/SVOM/Archived-DATA/GRM-DATA/L1B/daily"
E0 = dt.datetime(2017, 1, 1)
PRETRIG = 10.0

def met(s):
    w, _, f = s.rstrip("Z").partition(".")
    return (dt.datetime.strptime(w, "%Y-%m-%dT%H:%M:%S") - E0).total_seconds() + (float("0." + f) if f else 0.0)

def load(h):
    t = E0 + dt.timedelta(hours=h)
    fs = sorted(glob.glob(f"{A}/{t:%Y/%m/%d}/grm_evt/svom_grm_evt_{t:%y%m%d_%H}_v*"))
    if not fs: return None
    T, G, P = [], [], []
    with fits.open(fs[-1], memmap=False) as f:
        gti = np.array([(a, b) for a, b in zip(f["GTI"].data["START"], f["GTI"].data["STOP"])], float).reshape(-1, 2)
        for k in (1, 2, 3):
            d = f[f"EVENTS0{k}"].data
            tt = np.asarray(d["TIME"], float); pi = np.asarray(d["PI"])
            r = np.diff(tt)
            if len(r) and -r.min() > 1e-3: return None   # same exclusion as the search
            m = (np.asarray(d["EVT_TYPE"]) == 0) & (np.asarray(d["ANTI_COIN"]) == 0) & (pi >= 25) & (pi < 256)
            tt, pi = tt[m], pi[m]
            T.append(tt); P.append(pi); G.append(np.full(len(tt), k - 1, np.int8))
    T, G, P = map(np.concatenate, (T, G, P))
    ins = np.zeros(len(T), bool)
    for a, b in gti: ins |= (T >= a) & (T <= b)
    T, G, P = T[ins], G[ins], P[ins]
    o = np.argsort(T, kind="stable")
    return T[o], G[o], P[o], gti

BG = ((-2.0, -0.5), (0.5, 2.0)); TEST = (-0.1, 0.3); PAD = 1e-3

def zee(T, G, start, stop):
    nb = np.zeros(3); gap = 0.0
    for lo, hi in BG:
        i, j = np.searchsorted(T, [start + lo, start + hi])
        x = np.concatenate([[start + lo], T[i:j], [start + hi]]); gap = max(gap, np.diff(x).max())
        nb += np.bincount(G[i:j], minlength=3)
    c0, c1 = start - PAD, stop + PAD
    i, j = np.searchsorted(T, [start + TEST[0], start + TEST[1]])
    m = (T[i:j] < c0) | (T[i:j] > c1)
    nt = np.bincount(G[i:j][m], minlength=3)
    L = TEST[1] - TEST[0] - max(0.0, min(start + TEST[1], c1) - max(start + TEST[0], c0))
    ex = nb * L / 3.0
    p = max(poisson.sf(nt.sum() - 1, ex.sum()), 1e-300) if nt.sum() else 1.0
    e = nt - ex
    return nt.sum(), ex.sum(), (norm.isf(p) if gap <= 0.01 else np.nan), e, gap

def main():
    lst, w, nw, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    nr = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    hours = {}
    for r in csv.DictReader(open(lst)):
        s = met(r["start"]) if "T" in r["start"] else float(r["start"])
        h = int(s // 3600)
        if s - h * 3600 > 3590: h += 1        # next file has the 100 s lead-in
        r["s"] = s; r["e"] = met(r["stop"]) if "T" in r["stop"] else float(r["stop"])
        hours.setdefault(h, []).append(r)
    rng = np.random.default_rng(1000 + w)
    f = csv.writer(open(f"{out}/ee_{w}.csv", "w"))
    f.writerow("tag,start,dur_ms,count,n_best,n_window,obs,exp,z,e1,e2,e3,gap,pi25,pi50,pi75,rate,peak_n,peak_t,peak_lp".split(","))
    for k, h in enumerate(sorted(hours)):
        if k % nw != w: continue
        try: d = load(h)
        except Exception as x: print("ERR", h, x); d = None
        if d is None:
            for r in hours[h]: f.writerow([r["tag"], r["start"]] + [""] * 18)
            continue
        T, G, P, gti = d
        for r in hours[h]:
            s, e = r["s"], r["e"]
            pk = ["", "", ""]
            if r["tag"].startswith("T_"):       # trigger: take the densest 1 ms in [-2, +PRETRIG) as pseudo-candidate
                i, j = np.searchsorted(T, [s - 2, s + PRETRIG])
                x = T[i:j]
                if len(x) < 10: f.writerow([r["tag"], r["start"]] + [""] * 18); continue
                n = np.searchsorted(x, x + 1e-3) - np.arange(len(x)); q = int(n.argmax())
                a, b = np.searchsorted(T, [x[q] - 0.5, x[q] + 0.5]); c, g = np.searchsorted(T, [x[q] - 5e-3, x[q] + 6e-3])
                lam = max((b - a - (g - c)) / 0.989 * 1e-3, 1e-3)
                pk = [int(n[q]), "%.6f" % x[q], "%.2f" % (poisson.logsf(n[q] - 1, lam) / np.log(10))]
                s, e = x[q], x[min(q + n[q] - 1, len(x) - 1)]
            o, ex, z, g, gap = zee(T, G, s, e)
            i, j = np.searchsorted(T, [s - 5e-7, e + 5e-7])
            if r.get("bin"):
                b0 = s + float(r["delay"]); b1 = b0 + float(r["bin"])
            else: b0, b1 = s, e
            u, v = np.searchsorted(T, [b0 - 5e-7, b1 + 5e-7])
            q3 = np.percentile(P[u:v], [25, 50, 75]) if v > u else ["", "", ""]
            f.writerow([r["tag"], r["start"], "%.4f" % ((e - s) * 1e3), r.get("count", ""), v - u, j - i, o, "%.2f" % ex, "%.3f" % z]
                       + ["%.1f" % y for y in g] + ["%.5f" % gap] + list(q3) + ["%.0f" % (ex / 0.4)] + pk)
        if nr:
            H = h * 3600.0
            seg = [(max(a, H) + 2.1, min(b, H + 3600) - 2.1) for a, b in gti]; seg = [(a, b) for a, b in seg if b > a]
            if seg:
                L = np.array([b - a for a, b in seg]); c = rng.choice(len(seg), nr, p=L / L.sum())
                for q in c:
                    s = seg[q][0] + rng.random() * L[q]
                    o, ex, z, g, gap = zee(T, G, s, s + 3e-4)
                    f.writerow(["RANDOM", "%.6f" % s, "0.3", "", "", "", o, "%.2f" % ex, "%.3f" % z] + ["%.1f" % y for y in g] + ["%.5f" % gap, "", "", "", "%.0f" % (ex / 0.4), "", "", ""])
    print("DONE", w)
main()
