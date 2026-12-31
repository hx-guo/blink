"""Summary of a (partial) table of auditfiles.py. usage: py.sh auditsum.py <csv>"""
import collections, csv, sys
R = [r for r in csv.DictReader(open(sys.argv[1])) if r["error"] is not None]; P = {(r["inst"], r["day"].replace("-", ""), r["hour"]): r for r in csv.DictReader(open("ana/pile0.csv"))}
K = {"gecam-a": (3.5, .7), "gecam-b": (2.01, .7), "gecam-c": (1.55, .8)}; f = lambda r, c: float(r[c] or 0)
def cost(r):
    p = P.get((r["inst"], r["day"], r["hour"])); a, b = K[r["inst"]]; n = max(float(p["n_events"]), 0) if p else 0; return 1.35 * a * n / 1e6 * (n / max(float(p["gti_s"]), 30) / 5e4) ** b / 3600 if n else 0
for i in K:
    q = [r for r in R if r["inst"] == i and not r["error"]]; b = [r for r in q if r["pos_ok"] == "0"]
    if not q: continue
    print(i, "hours", len(q), "days %s..%s" % (min(r["day"] for r in q), max(r["day"] for r in q)), "errors", sum(r["inst"] == i and r["error"] != "" for r in R), "| wrong grd", sum(r["grd_ok"] == "0" for r in q), "cpd", sum(r["cpd_ok"] == "0" for r in q), "pos", len(b), collections.Counter((r["src"], "raw" if "raw" in r["match"] else "none" if "none" in r["match"] else "version") for r in b), "short", sum(r["short"] != "" for r in q), "late", sum(r["late"] != "" for r in q))
    print("   GTI s %.0f | no position: read by the search %.0f s, by the rule %.0f s, all versions together %.0f s" % (sum(f(r, "gti_in_hour") for r in q), sum(f(r, "pos_used_lack_s") if r["pos_ok"] == "0" else f(r, "pos_lack_s") for r in q), sum(f(r, "pos_lack_s") for r in q), sum(f(r, "pos_any_lack_s") for r in q)))
    g = [r for r in q if (f(r, "pos_used_lack_s") if r["pos_ok"] == "0" else f(r, "pos_lack_s")) - f(r, "pos_any_lack_s") > 2]; print("   hours that would gain > 2 s with all versions:", len(g), "%.0f s" % sum((f(r, "pos_used_lack_s") if r["pos_ok"] == "0" else f(r, "pos_lack_s")) - f(r, "pos_any_lack_s") for r in g), "cpu-h %.1f" % sum(map(cost, g)), "| rerun of every mismatch %.1f cpu-h" % sum(map(cost, b)))
    print("   GTI without CPD data: no file %d h (%.0f s), ends %.0f s" % (sum(r["cpd_versions"] == "0" for r in q), sum(f(r, "gti_in_hour") for r in q if r["cpd_versions"] == "0"), sum(f(r, "cpd_lack_s") for r in q if r["cpd_versions"] != "0")), "| wrong grd or cpd:", [(r["day"], r["hour"], r["src"], r["match"]) for r in q if "0" in (r["grd_ok"], r["cpd_ok"])][:6])
