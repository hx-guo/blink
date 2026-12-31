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
# The catalogue: the whole chain with S1 at fa_m <= 1e-5, |latitude| <= 38 deg on GECAM-C, then the GRB rule on what is left.
# A criterion whose data are missing removes nothing; those candidates are counted and marked in `undecided`.
import json, os
# Not one CPD event in 1 s on each side and in the best bin: the CPD gave no data, whatever the table count says (normal: at least 6 /s per unit).
silent = (F("cpd_live") > 0) & (env == 0) & (F("cpd_core") == 0)
nocpd = ~(F("cpd_live") > 0) | ~np.isfinite(F("cpd_core")) | silent
UND = {"cpd_excess": nocpd, "softer_than_background": ~(F("bg_n") > 0), "one_detector": np.array([not r["window"] for r in rows]), "cpd_background": ~np.isfinite(env) | silent}
C = [("position", ~S["pos"]), ("cluster_fa", ~(fa <= -5)), ("cpd_excess", ~S["S2 CPD"]), ("softer_than_background", ~S["S3 soft"]), ("one_detector", ~S["S3b det"]), ("cpd_background", ~S["S4 CPD bg"]), ("neighbors_10s", ~S["S5 isolated"])]
if sat == "c": C.append(("high_latitude", np.abs(F("lat")) > 38))
ev = {}
for p in glob.glob("ana/%s_%s_ev_?.csv.gz" % (tag, sat)):
    with gzip.open(p, "rt") as f: ev.update({r["start"]: r for r in csv.DictReader(f)})
def grb(r):
    e = ev.get(r["start"])
    if e is None or not float(e["gap"]) <= .01: return None
    return float(e["z"]) > 5 and float(e["share"]) < .6
if ev:
    g = [grb(r) for r in rows]; C.append(("grb", np.array([x is True for x in g]))); UND["grb"] = np.array([x is None for x in g])
keep = np.ones(len(rows), bool); reason = np.full(len(rows), "", object); steps = []
noside = np.array([r.get("bg_undecided", "0") == "1" for r in rows])   # exactside.py: gap, and too little live time on both sides
npub = lambda q: len(set(tgf[q]) - {""})
total, wide = sum(int(r["rows"]) for r in led), sum(int(r["rows10"]) for r in led)
for k, bad in C:
    x = keep & bad; reason[x] = k; keep &= ~bad; u = keep & UND.get(k, np.zeros(len(rows), bool))
    steps.append({"criterion": k, "removed": int(x.sum()), "left": int(keep.sum()), "published_left": npub(keep), "undecided_kept": int(u.sum())})
prov = keep & noside; keep &= ~prov
steps.append({"criterion": "to_provisional", "removed": int(prov.sum()), "left": int(keep.sum()), "published_left": npub(keep), "undecided_kept": 0})
man = {"instrument": "GECAM-" + sat.upper(), "tag": tag, "days": nd, "searched_seconds": sum(sec.values()), "pool": total,
       "short_bin": {"criterion": "best window >= 10 us", "removed": total - wide, "left": wide},
       "not_in_table": {"what": "fa_m > 10 per year, no background estimate or no position; counted with cluster_fa, not listed in the rejected table", "removed": wide - len(rows)},
       "listed": len(rows), "published_listed": NT, "steps": steps, "grb_applied": bool(ev), "catalog": int(keep.sum()), "published_in_catalog": npub(keep), "provisional": int(prov.sum())}
json.dump(man, open("ana/%s_%s_manifest.json" % (tag, sat), "w"), indent=1)
cols = [c for c in rows[0] if c != "window"]
# GECAM-C before its detectors got their final setting: thresholds changed and pulses locked to the second ended on 2022-09-27 (cfgh.py, ccfg.py, lock.py).
# A mark only: numbers are given without and with these events.
COMM = "2022-09-28"
comm = np.array([sat == "c" and r["start"][:10] < COMM for r in rows])
man["commissioning"] = {"satellite": "GECAM-C", "before": COMM, "catalog": int((keep & comm).sum()), "searched_seconds": sum(float(r["searched_s"]) for r in led if sat == "c" and r["day"] < COMM.replace("-", ""))}
json.dump(man, open("ana/%s_%s_manifest.json" % (tag, sat), "w"), indent=1)
def undecided(i): return " ".join(k for k, u in UND.items() if u[i])
for name, q in (("catalog", keep), ("provisional", prov), ("rejected", ~keep & ~prov)):
    with gzip.open("ana/%s_%s_%s.csv.gz" % (tag, sat, name), "wt") as f:
        w = csv.writer(f); w.writerow(cols + ["undecided", "commissioning"] + (["reason"] if name == "rejected" else []))
        for i in np.flatnonzero(q): w.writerow([rows[i][c] for c in cols] + [undecided(i), int(comm[i])] + ([reason[i]] if name == "rejected" else []))
print("catalogue: pool %d, short_bin removed %d, not listed %d" % (total, total - wide, wide - len(rows)))
if sat == "c": print("  commissioning (before %s): %d of the catalogue, %.1f d; after it %d" % (COMM, (keep & comm).sum(), man["commissioning"]["searched_seconds"] / 86400, (keep & ~comm).sum()))
for x in steps: print("  %(criterion)-24s removed %(removed)7d -> %(left)6d, published %(published_left)3d, undecided kept %(undecided_kept)d" % x)
if not ev: print("  no ev files: the GRB rule has not been applied")
