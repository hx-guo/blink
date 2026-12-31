"""Catalogue with the recorded (<tag>0) and with the exact background live time (<tag>1). usage: exactcmp.py <tag> [exact file of <tag>1]"""
import collections, csv, gzip, json, os, sys
T = sys.argv[1]; rd = lambda p: list(csv.DictReader((gzip.open if p.endswith("gz") else open)(p, "rt")))
E = {}
for r in rd(sys.argv[2] if len(sys.argv) > 2 else "ana/exact.csv"): E[(r["inst"], r["start"], r["stop"])] = r
L = rd("ana/%s_list.csv" % T); pub = rd("/scratchfs2/gecam/guohx/team2610/gecam/gecam_tgf_catalog.csv"); out = []
scan = collections.defaultdict(list); K = set()   # the independent gap scan: gaps of at least 1 s
for r in rd("ana/gap_v4.csv"):
    k = (r["inst"], r["day"], r["hour"]); K.add(k)
    if r["gaps"]: scan[k] = [tuple(map(float, x.split(":"))) for x in r["gaps"].split(";")]
for s in "abc":
    i = "gecam-" + s; Q = [E.get((i, r["start"], r["stop"])) for r in L if r["inst"] == i]; q = [x for x in Q if x]; f = [float(x["factor"]) for x in q]; big = [x for x in q if float(x["factor"]) > 1]
    print("== GECAM-" + s.upper(), "candidates fa_m <= 1e-2: %d, no value %d, changed %d (factor > 1.1: %d, > 2: %d), blanks kept as a TGF's own %d, no rate %d" % (len(Q), len(Q) - len(q), len(big), sum(x > 1.1 for x in f), sum(x > 2 for x in f), sum(int(x["own_blanks"]) > 0 for x in q), sum(int(x["undecided"]) > 0 for x in q)))
    print("   unchanged candidates with detector-by-detector factor > 1.05:", sum(float(x["factor_det"]) > 1.05 and float(x["factor"]) == 1 for x in q), "> 1.5:", sum(float(x["factor_det"]) > 1.5 and float(x["factor"]) == 1 for x in q))
    from pilecand import met
    from gev import EPOCH
    n = collections.Counter()
    for x in q:
        k = (i, x["start"][:10], x["start"][11:13])
        if k not in K: continue
        m = met(x["start"], EPOCH[s]) + float(x["t0_us"]) * 1e-6; near = any(q1 > m - .5 and p1 < m + .5 + float(x["bin_us"]) * 1e-6 for p1, q1 in scan.get(k, [])); n[(near, float(x["factor"]) > 1)] += 1
    print("   scanned hours: gap >= 1 s in the background window and changed %d, not changed %d | no such gap but changed (shorter gaps) %d, not changed %d" % (n[(True, True)], n[(True, False)], n[(False, True)], n[(False, False)]))
    M = [json.load(open("ana/%s%d_%s_manifest.json" % (T, j, s))) for j in (0, 1)]
    for a, b in zip(M[0]["steps"], M[1]["steps"]): print("   %-24s removed %7d -> %7d   left %7d -> %7d   published %d -> %d" % (a["criterion"], a["removed"], b["removed"], a["left"], b["left"], a["published_left"], b["published_left"]))
    C = [{r["start"]: r for r in rd("ana/%s%d_%s_catalog.csv.gz" % (T, j, s))} for j in (0, 1)]; J = {r["start"]: r["reason"] for r in rd("ana/%s1_%s_rejected.csv.gz" % (T, s))}
    J.update({r["start"]: "provisional" for r in rd("ana/%s1_%s_provisional.csv.gz" % (T, s))})
    J0 = {r["start"]: r["reason"] for r in rd("ana/%s0_%s_rejected.csv.gz" % (T, s))}
    ww = {}
    for j in (0, 1): 
        p = "ana/%s%d_%s_ww.csv.gz" % (T, j, s)
        if os.path.exists(p): ww.update({r["start"]: r for r in rd(p)})
    ass = lambda k: "no row" if k not in ww else ww[k]["assoc"] if ww[k]["cov"] == "1" else "not covered"
    print("   catalogue %d -> %d" % (len(C[0]), len(C[1])), "with lightning %d -> %d" % tuple(sum(ass(k) in ("1", "True", "true") for k in c) for c in C), "lightning values", dict(collections.Counter(ass(k) for k in C[0])))
    for k in sorted(set(C[0]) ^ set(C[1])):
        r = C[0].get(k) or C[1][k]; x = E.get((i, r["start"], r["stop"])); g = k in C[0]
        out.append([i, k, "gone" if g else "new", J.get(k, "") if g else J0.get(k, ""), r["log10_fa_m_recorded"], x and x["factor"], r["tgf"], ass(k), r["nb10"], r["lat"], r["lon"]])
        print("  ", *out[-1])
    print("   kept with factor > 1:", [(k, C[0][k]["log10_fa_m"][:6], r["log10_fa_m"][:6], r["live_factor"], ass(k)) for k, r in C[1].items() if float(r["live_factor"]) > 1 and k in C[0]])
    if s == "b":
        R = [{}, {}]; g = 0
        for j in (0, 1):
            for w in range(8):
                for r in rd("ana/%s%d_b_%d_rows.csv.gz" % (T, j, w)):
                    if r["tgf"]: R[j].setdefault(r["tgf"], []).append(r)
        c = [{r["tgf"] for r in x.values()} - {""} for x in C]; d = [t for t in R[0] if sorted((r["start"], r["log10_fa_m"], r["nb10"]) for r in R[0][t]) != sorted((r["start"], r["log10_fa_m"], r["nb10"]) for r in R[1][t])]
        own = [r["tgf"] for v in R[1].values() for r in v if int((E.get((i, r["start"], r["stop"])) or {"own_blanks": 0})["own_blanks"])]
        print("   published TGFs %d, with rows %d, in the catalogue %d -> %d, lost %s, any value differs %d %s, own blanks at %s" % (len(pub), len(R[0]), len(c[0]), len(c[1]), sorted(c[0] - c[1]), len(d), d, sorted(set(own))))
with open("ana/%s_exactcmp.csv" % T, "w") as f: w = csv.writer(f); w.writerow("inst start what reason log10_fa_m_recorded factor tgf assoc nb10 lat lon".split()); w.writerows(out)
print("CMP_END gone or new", len(out))
