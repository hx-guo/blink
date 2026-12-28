"""NaI + BGO against BGO only, on the same days.

Both runs use the same search; one loads 12 NaI + 2 BGO (three groups, two must be significant),
the other the two BGO.  Judged by samples that depend on neither run: on-board TGF triggers, and
WWLLN association at the true time against +-300 s.  Printed with and without the overflow-pair veto.

* recovery of the on-board TGF triggers in the pool and below each f_a;
* candidates, associated and chance numbers against f_a: at equal chance, the net number of
  associated candidates is the relative completeness, and the number of candidates the background;
* the significant candidates matched between the runs (10 ms): in both, only in one, and the
  association of each group;
* duration-weighted purity, with the TGF association rates r(d) of the catalogue period.

Usage: gbm_nai_compare.py <days.txt> <nai_feat.csv> <nai_ww.csv> <bgo_feat.csv> <bgo_ww.csv> <fermigtrig.txt>
"""
import csv
import sys

import numpy as np

from gbm_trig_match import load_triggers

EDGES = [50, 100, 200, 400]
R_D = np.array([0.658, 0.526, 0.370, 0.160, 0.043])  # gbm_purity_duration.py, 2012-11..2016-07
THRESHOLDS = (1e-7, 1e-5, 1e-3, 1e-2, 1e-1, 1)


class Run:
    def __init__(self, feat, ww, days):
        w = {r["start"]: r for r in csv.DictReader(open(ww))}
        rows = sorted((r for r in csv.DictReader(open(feat)) if r["start"][:10] in days), key=lambda r: float(r["peak_met"]))
        missing = [r for r in rows if r["start"] not in w]
        assert not missing, f"{len(missing)} candidates of {feat} have no WWLLN row"
        col = lambda k: np.array([float(r[k] or "nan") for r in rows])
        self.t, self.fa, self.bin = col("peak_met"), col("fa"), col("bin_us")
        dt = col("pair_dt_us")
        self.pair = np.isfinite(dt) & (dt <= 1000)
        self.assoc = np.array([int(w[r["start"]]["assoc"]) for r in rows])
        self.chance = np.array([(int(w[r["start"]]["assoc_p300"]) + int(w[r["start"]]["assoc_m300"])) / 2 for r in rows])
        self.rows = rows


def near(a, b, tol=0.010):
    """For every time in a, is there one in b within tol?"""
    if not len(b):
        return np.zeros(len(a), bool)
    i = np.clip(np.searchsorted(b, a), 1, max(len(b) - 1, 1))
    return np.minimum(np.abs(a - b[np.minimum(i, len(b) - 1)]), np.abs(a - b[i - 1])) <= tol


def main(days, nf, nw, bf, bw, trig):
    days = set(open(days).read().split())
    runs = {"NaI+BGO": Run(nf, nw, days), "BGO only": Run(bf, bw, days)}
    T = np.array([t for t, typ, name in load_triggers(trig)
                  if typ == "TGF" and "20%s-%s-%s" % (name[2:4], name[4:6], name[6:8]) in days])
    print(f"{len(days)} days, {len(T)} on-board TGF triggers")
    for veto in (False, True):
        print("== overflow-pair veto", "on" if veto else "off")
        for name, r in runs.items():
            keep = ~r.pair if veto else np.ones(len(r.t), bool)
            print(f"{name}: {keep.sum()} candidates = {keep.sum()/len(days):.1f} per day")
            for x in THRESHOLDS:
                m = keep & (r.fa <= x)
                hit = [bool(np.any(m & (r.t >= t - 0.017) & (r.t <= t + 0.001))) for t in T]
                net = r.assoc[m] - r.chance[m]
                p = (np.bincount(np.digitize(r.bin[m], EDGES), net, 5) / R_D).sum() / max(m.sum(), 1)
                print(f"  fa<={x:7.0e} N {m.sum():5d} associated {r.assoc[m].sum():4d} chance {r.chance[m].sum():5.1f} "
                      f"purity(d) {p:.2f}  triggers {sum(hit)}/{len(T)} = {100*np.mean(hit) if len(T) else 0:.1f}%")
        a, b = runs.values()
        for x in (1e-5, 1e-3):
            sa = (a.fa <= x) & (~a.pair if veto else True)
            sb = (b.fa <= x) & (~b.pair if veto else True)
            ina, inb = near(a.t[sa], b.t[sb]), near(b.t[sb], a.t[sa])
            print(f"  fa<={x:g}: in both {ina.sum()} (associated {a.assoc[sa][ina].sum()}); "
                  f"only NaI+BGO {(~ina).sum()} (associated {a.assoc[sa][~ina].sum()}, chance {a.chance[sa][~ina].sum():.1f}, "
                  f"in the BGO pool at any fa {near(a.t[sa][~ina], b.t).sum()}); "
                  f"only BGO {(~inb).sum()} (associated {b.assoc[sb][~inb].sum()}, chance {b.chance[sb][~inb].sum():.1f}, "
                  f"in the NaI+BGO pool {near(b.t[sb][~inb], a.t).sum()})")


if __name__ == "__main__":
    main(*sys.argv[1:])
