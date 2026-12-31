"""What the CPD live time changes in S4. usage: exactcpdcmp.py <tag before> <tag after>"""
import collections, csv, gzip, json, os, sys
A, B = sys.argv[1:3]; rd = lambda p: list(csv.DictReader((gzip.open if p.endswith("gz") else open)(p, "rt"))); X = rd("ana/%s_cpd.csv" % B); out = []
for s in "abc":
    q = [x for x in X if x["inst"] == "gecam-" + s]; c = [float(x["factor"]) > 1 for x in q]; g = [float(x["grd_factor"]) > 1 for x in q]
    print("== GECAM-%s candidates fa_m <= 1e-3 with CPD %d, rate corrected %d, own blanks %d, no rate %d, count differs from the search %d | corrected in GRD and CPD %d, only GRD %d, only CPD %d" % (s.upper(), len(q), sum(c), sum(int(x["own_blanks"]) > 0 for x in q), sum(int(x["undecided"]) > 0 for x in q),
        sum(x["n_acd_bg"] != x["counted"] for x in q), sum(a and b for a, b in zip(c, g)), sum(b and not a for a, b in zip(c, g)), sum(a and not b for a, b in zip(c, g))))
    print("   count differs, first ones:", [(x["start"], x["n_acd_bg"], x["counted"]) for x in q if x["n_acd_bg"] != x["counted"]][:8])
    M = [json.load(open("ana/%s_%s_manifest.json" % (t, s))) for t in (A, B)]
    for a, b in zip(*(m["steps"] for m in M)): print("   %-24s removed %7d -> %7d   left %7d -> %7d   published %d -> %d" % (a["criterion"], a["removed"], b["removed"], a["left"], b["left"], a["published_left"], b["published_left"]))
    C = [{r["start"]: r for r in rd("ana/%s_%s_catalog.csv.gz" % (t, s))} for t in (A, B)]; p = "ana/%s_%s_ww.csv.gz" % (A, s); w = {r["start"]: r for r in rd(p)} if os.path.exists(p) else {}
    ass = lambda k: "no row" if k not in w else w[k]["assoc"] if w[k]["cov"] == "1" else "not covered"; J = {r["start"]: r for r in rd("ana/%s_%s_rejected.csv.gz" % (B, s))}
    print("   catalogue %d -> %d" % tuple(map(len, C)))
    print("   in the catalogue with a CPD blank that could not be judged:", [(x["start"], "env %.0f" % float(C[1][x["start"]]["cpd_env"]), "factor", x["factor"], ass(x["start"])) for x in q if int(x["undecided"]) and x["start"] in C[1]])
    for k in sorted(set(C[0]) - set(C[1])): r = J[k]; out.append(["gecam-" + s, k, "gone", r["reason"], r["cpd_env_recorded"], r["cpd_env"], r["cpd_factor"], r["tgf"], ass(k), r["lat"], r["lon"]]); print("  ", *out[-1])
    for k in sorted(set(C[1]) - set(C[0])): r = C[1][k]; out.append(["gecam-" + s, k, "back", "", r["cpd_env_recorded"], r["cpd_env"], r["cpd_factor"], r["tgf"], ass(k), r["lat"], r["lon"]]); print("   BACK", *out[-1])
with open("ana/%s_cpdcmp.csv" % B, "w") as f: w = csv.writer(f); w.writerow("inst start what reason cpd_env_recorded cpd_env factor tgf assoc lat lon".split()); w.writerows(out)
print("CPDCMP_END gone %d back %d" % (sum(x[2] == "gone" for x in out), sum(x[2] == "back" for x in out)))
