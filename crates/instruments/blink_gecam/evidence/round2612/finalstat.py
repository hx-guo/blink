"""Final statistics of a chain tag: counts, live time, rates, published recovery, WWLLN purity, and every change against an earlier tag.
usage: finalstat.py <tag> <old tag> <audit csv>
Live time = searched seconds - seconds without events in hours the old program searched (gap_v4.csv) - seconds without a position (audit). Where an hour has
both, the overlap is not known; it is bounded and the full sum is subtracted, never more than the hour's GTI."""
import collections, csv, gzip, json, sys, tarfile, datetime as dt
import numpy as np
from scipy.stats import beta, chi2
tag, old, aud = sys.argv[1:4]; NS = {"a": 2, "b": 8, "c": 4}; COMM = "20220928"
def cp(k, n): return (0 if k == 0 else beta.ppf(.025, k, n-k+1)), (1 if k == n else beta.ppf(.975, k+1, n-k))
def tab(t, s, what):
    with gzip.open("ana/%s_%s_%s.csv.gz" % (t, s, what), "rt") as f: return list(csv.DictReader(f))
def sec(s): h, _, f = s.rstrip("Z").partition("."); return dt.datetime.fromisoformat(h + "+00:00").timestamp() + float("0." + (f or "0"))
def led(t, s): return {r["day"]: r for i in range(NS[s]) for r in csv.DictReader(open("ana/%s_%s_%d_ledger.csv" % (t, s, i)))}
gap = {(r["inst"], r["day"].replace("-", ""), r["hour"]): float(r["empty_hour"] or 0) for r in csv.DictReader(open("ana/gap_v4.csv"))}
A = list(csv.DictReader(open(aud))); print("audit hours", len(A), "sources", dict(collections.Counter(r["src"] for r in A)))
bad = [r for r in A if r["grd_ok"] == "0" or r["cpd_ok"] == "0" or (r["pos_ok"] == "0" and "raw" not in r["match"]) or r["error"]]; print("wrong files or errors:", len(bad))
f = lambda r, c: float(r[c] or 0)
for s in "abc":
    i = "gecam-" + s; L = led(tag, s); day = {d: [float(r["searched_s"]), 0., 0., 0., 0.] for d, r in L.items()}; done = collections.Counter()
    for r in A:
        if r["inst"] != i or r["day"] not in day: continue
        k = (i, r["day"], r["hour"]); g = f(r, "gti_in_hour")
        e = gap.get(k, 0.) if "rerun" not in r["src"] and "patch" not in r["src"] and r["src"][:1] not in "rgp" else 0.
        p = f(r, "pos_used_lack_s") if r["pos_ok"] == "0" else f(r, "pos_lack_s"); x = day[r["day"]]
        e, p = min(e, g), min(p, g); cut = min(e + p, g); x[1] += e; x[2] += p; x[3] += cut; x[4] += min(e, p, max(0, cut - max(e, p))) if e and p else 0; done[r["src"]] += e > 0
    C = tab(tag, s, "catalog"); W = {r["start"]: r for r in tab(tag, s, "ww")}
    for lab, sel in [("all", lambda d: True)] + ([("from 2022-09-28", lambda d: d >= COMM), ("before 2022-09-28", lambda d: d < COMM)] if s == "c" else []):
        v = np.array([x for d, x in day.items() if sel(d)]); T, e, p, cut, ov = v.sum(0); live = (T - cut) / 86400
        q = [r for r in C if sel(r["start"][:10].replace("-", ""))]; n = len(q); pub = {r["tgf"] for r in q if r["tgf"]}
        print("== GECAM-%s %s: days %d, catalogue %d, published %d | searched %.0f s, empty %.0f, no position %.0f, subtracted %.0f (overlap at most %.0f) -> live %.2f d | rate %.3f +- %.3f /d" % (s.upper(), lab, len(v), n, len(pub), T, e, p, cut, ov, live, n / live, n ** .5 / live))
        for g, h in (("all", lambda r: True), ("published", lambda r: r["tgf"]), ("not published", lambda r: not r["tgf"])):
            w = [W[r["start"]] for r in q if h(r) and r["start"] in W and W[r["start"]]["cov"] == "1"]; k = sum(r["assoc"] == "1" for r in w)
            if w: lo, hi = cp(k, len(w)); print("   WWLLN %-13s %d/%d = %.1f%% [%.1f, %.1f], chance %.2f" % (g, k, len(w), 100*k/len(w), 100*lo, 100*hi, sum(float(r["chance"] or 0) for r in w)))
        if lab == "all": print("   in the catalogue without a WWLLN row:", sum(r["start"] not in W for r in q), "| undecided marks", dict(collections.Counter(r["undecided"] for r in q if r["undecided"])), "| provisional", len(tab(tag, s, "provisional")))
        for y in sorted({d[:4] for d in day if sel(d)}):
            t = sum(x[0] - x[3] for d, x in day.items() if d[:4] == y and sel(d)) / 86400; m = sum(r["start"][:4] == y for r in q)
            if t > 0: print("     %s live %.1f d, %d events, %.2f +- %.2f /d" % (y, t, m, m / t, m ** .5 / t))
    O = tab(old, s, "catalog"); Lo = led(old, s); S = {(r["day"], r["hour"]): r["src"] for r in A if r["inst"] == i}
    def match(X, Y):
        t = np.array(sorted(sec(r["start"]) for r in Y)); u = []
        for r in X:
            z = sec(r["start"]); j = np.searchsorted(t, z); d = min([abs(t[k] - z) for k in (j - 1, j) if 0 <= k < len(t)] or [9e9])
            if d > 2e-3: u.append(r)
        return u
    new, gone = match(C, O), match(O, C); src = lambda r: S.get((r["start"][:10].replace("-", ""), r["start"][11:13]), "?")
    why = collections.Counter("day searched since" if r["start"][:10].replace("-", "") not in Lo else "hour replaced, " + src(r) for r in new)
    print("   against %s: %d -> %d, new %d %s, gone %d" % (old, len(O), len(C), len(new), dict(why), len(gone)))
    with open("ana/%s_%s_new.csv" % (tag, s), "w") as o:
        w = csv.writer(o); w.writerow("start tgf log10_fa_m n_core bin_us lat lon assoc cov undecided day_was_there hour_source".split())
        for r in new: x = W.get(r["start"], {}); w.writerow([r["start"], r["tgf"], r["log10_fa_m"], r["n_core"], r["bin_us"], r["lat"], r["lon"], x.get("assoc"), x.get("cov"), r["undecided"], int(r["start"][:10].replace("-", "") in Lo), src(r)])
    R = tab(tag, s, "rejected") if gone else []; WO = {r["start"]: r for r in tab(old, s, "ww")} if gone else {}
    for r in gone:
        z = sec(r["start"]); n = [x for x in R if x["start"][:10] == r["start"][:10] and abs(sec(x["start"]) - z) < 2e-3]; x = WO.get(r["start"], {})
        print("   GONE", r["start"], "tgf", r["tgf"] or "-", "log fa_m", r["log10_fa_m"], "WWLLN", x.get("assoc"), "cov", x.get("cov"), "src", src(r), "| now:", [(y["reason"], y["log10_fa_m"], y["nb10"], y["p_cpd"], y["cpd_env"]) for y in n] or "no candidate")
    chg = {r["start"]: r for r in O}; d = [(r["start"], chg[r["start"]]["log10_fa_m"], r["log10_fa_m"]) for r in C if r["start"] in chg and abs(float(r["log10_fa_m"]) - float(chg[r["start"]]["log10_fa_m"])) > .01]; print("   same start, other fa_m:", len(d), d[:5])
if True:
    P = {r["tgf"] for r in tab(tag, "b", "catalog") if r["tgf"]}; Po = {r["tgf"] for r in tab(old, "b", "catalog") if r["tgf"]}; print("published: now", len(P), "new", sorted(P - Po), "lost", sorted(Po - P))
print("FINALSTAT_END")
