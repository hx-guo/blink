"""Merge sel.py shards of one satellite and walk the S1..S5 chain. usage: chain.py <a|b|c> <tag> <shards> <expected_days>"""
import csv, glob, gzip, sys, collections
import numpy as np
from scipy.stats import beta
sat, tag, ns, nd = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
led = [r for i in range(ns) for r in csv.DictReader(open("ana/%s_%s_%d_ledger.csv" % (tag, sat, i)))]
assert len({r["day"] for r in led}) == len(led) == nd, (len(led), nd)
sec = collections.Counter()
for r in led: sec[r["day"][:4]] += float(r["searched_s"])
tot = sum(sec.values()) / 86400
rows = []
for i in range(ns):
    with gzip.open("ana/%s_%s_%d_rows.csv.gz" % (tag, sat, i), "rt") as f: rows += list(csv.DictReader(f))
print("== GECAM-%s days %d searched %.1f d, rows>=10us %d of %d, bad position %d, kept rows %d" % (sat.upper(), nd, tot, sum(int(r["rows10"]) for r in led), sum(int(r["rows"]) for r in led), sum(int(r["badpos"]) for r in led), len(rows)))
F = lambda k: np.array([float(r[k]) for r in rows])
tgf = np.array([r["tgf"] for r in rows]); yr = np.array([r["start"][:4] for r in rows]); alt = F("alt_km")
env = F("cpd_env")
S = {"pos": (alt > 100) & (alt < 900), "S1 fa_m<=1e-3": F("log10_fa_m") <= -3, "S2 CPD": F("p_cpd") >= 1e-3, "S3 soft": F("p_soft") >= .05, "S3b det": F("p_det") >= 1e-3,
     "S4 CPD bg": ~(env > 300), "S5 isolated": F("nb10") <= 1}
def cp(k, n): return (0 if k == 0 else beta.ppf(.025, k, n-k+1)), (1 if k == n else beta.ppf(.975, k+1, n-k))
truth = set(tgf) - {""}; NT = len(truth)
m = np.ones(len(rows), bool); surv = truth
for k, v in S.items():
    b0 = (m & (tgf == "")).sum(); m &= v
    alone = {t for t in truth if not (v & (tgf == t)).any()}
    s2 = set(tgf[m]) - {""}
    lo, hi = cp(len(surv)-len(s2), len(surv)) if surv else (0, 0)
    print("%-14s other %8d -> %7d (%.3f/d)  truth %d -> %d, killed here %.1f%% [%.1f, %.1f], fails alone %d: %s" % (k, b0, (m & (tgf == "")).sum(), (m & (tgf == "")).sum()/tot, len(surv), len(s2),
        100*(len(surv)-len(s2))/max(len(surv), 1), 100*lo, 100*hi, len(alone), sorted(alone) if len(alone) < 9 else ""))
    surv = s2
# leave-one-out: what each step removes given all the others
for k in list(S)[2:]:
    o = np.ones(len(rows), bool)
    for q, v in S.items():
        if q != k: o &= v
    t = set(tgf[o]) - set(tgf[o & S[k]]) - {""}
    n = (o & (tgf == "")).sum(); r = (o & ~S[k] & (tgf == "")).sum()
    print("  only %-12s removes other %d/%d (%.0f%%)  truth %d/%d %s" % (k, r, n, 100*r/max(n, 1), len(t), len(set(tgf[o])-{""}), sorted(t)))
fa = F("log10_fa_m"); A = fa <= -5
if NT: lo, hi = cp(len(surv), NT); print("recovered %d/%d = %.1f%% [%.1f, %.1f]; tier A %d" % (len(surv), NT, 100*len(surv)/NT, 100*lo, 100*hi, len(set(tgf[m & A])-{""})))
for y in sorted(sec):
    q = m & (tgf == "") & (yr == y); print("  %s searched %.1f d: other tier A %d (%.2f/d) tier B %d (%.2f/d)" % (y, sec[y]/86400, (q & A).sum(), (q & A).sum()/max(sec[y]/86400, 1e-9), (q & ~A).sum(), (q & ~A).sum()/max(sec[y]/86400, 1e-9)))
for t in sorted(truth - surv):
    j = [i for i in range(len(rows)) if tgf[i] == t]; j.sort(key=lambda i: fa[i])
    r = rows[j[0]]; print("  lost", t, "log fa_m %.1f p_cpd %.3g p_soft %.3g p_det %.3g env %.0f nb10 %s bin %s" % tuple([fa[j[0]]] + [float(r[k]) for k in ("p_cpd", "p_soft", "p_det", "cpd_env")] + [r["nb10"], r["bin_us"]]))
with gzip.open("ana/%s_%s_selected.csv.gz" % (tag, sat), "wt") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows([rows[i] for i in np.flatnonzero(m)])
print("selected rows", m.sum())
# the catalogue (DECISIONS 7, 8): fa_m <= 1e-5 after S1..S5; GECAM-C also |latitude| <= 38 deg
lat = np.abs(F("lat")); keep = m & A; print("catalogue: chain and fa_m <= 1e-5: %d" % keep.sum())
if sat == "c":
    hi = keep & (lat > 38); keep &= ~hi
    print("  removed at |latitude| > 38 deg: %d (published among them %d) -> %d" % (hi.sum(), len(set(tgf[hi]) - {""}), keep.sum()))
print("  published in the catalogue %d of %d" % (len(set(tgf[keep]) - {""}), NT))
with gzip.open("ana/%s_%s_catalog.csv.gz" % (tag, sat), "wt") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows([rows[i] for i in np.flatnonzero(keep)])
