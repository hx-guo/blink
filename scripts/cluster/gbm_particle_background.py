"""Do candidates follow the radiation environment?  Rates against Kp (whole period, live time per hour) and against
the dipole L (2012-11..2016-07, live time from the exposure map).

Classes: clean = fa <= 1e-3 after train, GRB, overflow pair, gap and missing Z; weak = 1e-3 < fa <= 20 without pair and
train; pair = after an overflow pair, any fa; none = clean, not associated and without lightning nearby.
TGFs follow lightning, so their L distribution is not flat; Kp has no such confusion, except a slow drift with the
solar cycle, tested separately with the rate per year taken out.

Usage: gbm_particle_background.py <pool.csv> <features.csv,...> <hour_live.csv> <expo_map.csv> <Kp_ap_since_1932.txt>
"""
import collections
import csv
import datetime as dt
import sys

import numpy as np
from scipy.stats import chi2

from gbm_features import mag

KP_EDGES = [1, 2, 3, 4, 5]
L_EDGES = [1.1, 1.15, 1.2, 1.3, 1.4, 1.5]


def table(name, edges, live, classes, expect=None):
    lab = ["<%g" % edges[0]] + ["%g-%g" % (a, b) for a, b in zip(edges, edges[1:])] + [">=%g" % edges[-1]]
    print("==", name, " live days:", " ".join("%s:%.0f" % (l, x / 86400) for l, x in zip(lab, live)))
    for c, n in classes.items():
        e = live * n.sum() / live.sum() if expect is None else expect[c]
        k = e > 0
        x2 = ((n - e)[k] ** 2 / e[k]).sum()
        print("%6s N %5d  observed/expected " % (c, n.sum()),
              " ".join("%.2f+-%.2f" % (a / b, max(a, 1) ** .5 / b) if b > 0 else "-" for a, b in zip(n, e)),
              " chi2 %.1f/%d p %.2g" % (x2, k.sum() - 1, chi2.sf(x2, k.sum() - 1)))


def main(pool, feats, hours, expo, kpfile):
    F = {r["start"]: r for p in feats.split(",") for r in csv.DictReader(open(p))}
    kp = {}
    for line in open(kpfile):
        if line[0] != "#" and "2012" <= line[:4] <= "2027":
            c = line.split()
            kp[c[0] + c[1] + c[2], int(float(c[3]))] = float(c[7])
    P = list(csv.DictReader(open(pool)))

    def cls(r):
        f = F[r["start"]]
        pair = r["pair"] == "1" or float(f["pair_dt_us"] or "nan") <= 1000
        if pair:
            return ["pair"]
        if r["train"] == "1":
            return ["train"]
        if float(r["fa"]) > 1e-3:
            return ["weak"]
        if r["burst"] == "1" or r["gap"] == "1" or r["z"] == "":
            return []
        return ["clean"] + (["none"] if r["assoc"] == "0" and float(r["coinc"] or 0) == 0 else [])

    C = [cls(r) for r in P]
    key = lambda d, h: kp[d, h // 3 * 3]
    live = np.zeros(6)
    ly = collections.defaultdict(lambda: np.zeros(6))
    for r in csv.DictReader(open(hours)):
        q = np.digitize(key(r["date"], int(r["hour"])), KP_EDGES)
        live[q] += float(r["live"])
        ly[r["date"][:4]][q] += float(r["live"])
    n = collections.defaultdict(lambda: np.zeros(6))
    ny = collections.defaultdict(lambda: collections.Counter())
    for r, cs in zip(P, C):
        s = r["start"]
        q = np.digitize(key(s[:10].replace("-", ""), int(s[11:13])), KP_EDGES)
        for c in cs:
            n[c][q] += 1
            ny[c][s[:4]] += 1
    table("Kp", KP_EDGES, live, n)
    table("Kp, rate per year taken out", KP_EDGES, live, n,
          {c: sum(ly[y] / ly[y].sum() * k for y, k in ny[c].items()) for c in n})
    print("per live year:", {c: {y: round(k / ly[y].sum() * 31557600) for y, k in sorted(ny[c].items())} for c in n})

    live = np.zeros(7)
    for i, j, s in csv.reader(open(expo)):
        _, L = mag(int(i) - 89.5, (int(j) + .5 + 180) % 360 - 180, 550e3)
        live[np.digitize(L, L_EDGES)] += float(s)
    n = collections.defaultdict(lambda: np.zeros(7))
    for r, cs in zip(P, C):
        if r["start"] < "2016-08":
            _, L = mag(float(r["lat"]), float(r["lon"]), 550e3)
            for c in cs + (["assoc"] if "clean" in cs and r["assoc"] == "1" else []):
                n[c][np.digitize(L, L_EDGES)] += 1
    table("dipole L, 2012-11..2016-07", L_EDGES, live, n)


if __name__ == "__main__":
    main(*sys.argv[1:])
