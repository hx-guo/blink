"""Catalogue with and without the random sample of hours searched again (check_cmp.sh). Lists every difference; none is allowed."""
import collections, csv, gzip, os, sys
F, T0, T1 = (sys.argv[1:] + ["check_all.txt", "k0", "k1"])[:3] if len(sys.argv) > 3 else ("check_all.txt", "k0", "k1")   # list of hours, tag before, tag after
H = {(l.split()[0][-1], l.split()[1], h) for l in open(F) for h in l.split()[2].split(",")}; bad = 0
for s in "abc":
    if not os.path.exists("ana/%s_%s_catalog.csv.gz" % (T0, s)): continue
    A, B = ({r["start"]: r for r in csv.DictReader(gzip.open("ana/%s_%s_catalog.csv.gz" % (t, s), "rt"))} for t in (T0, T1)); L = [[r for r in csv.DictReader(open("ana/%s_%s_0_ledger.csv" % (t, s)))] for t in (T0, T1)]
    here = lambda C: sum((s, k[:10], k[11:13]) in H for k in C); rows = [collections.Counter() for _ in "01"]
    for q, t in enumerate((T0, T1)):
        for r in csv.DictReader(gzip.open("ana/%s_%s_0_rows.csv.gz" % (t, s), "rt")): rows[q][(s, r["start"][:10], r["start"][11:13]) in H] += 1
    d = sorted(set(A) ^ set(B)); c = [k for k in A if k in B and any(A[k][x] != B[k][x] for x in ("count", "log10_fa_m", "nb10", "undecided"))]; bad += len(d)
    print("GECAM-" + s.upper(), "days %d, sample hours %d | catalogue %d -> %d, of them in sample hours %d -> %d | gone or new:" % (len(L[0]), sum(k[0] == s for k in H), len(A), len(B), here(A), here(B)), [(k, "gone" if k in A else "new") for k in d], "| same event, other values:", [(k, A[k]["log10_fa_m"], B[k]["log10_fa_m"]) for k in c], "| rows in the table, sample hours %d -> %d | live %.0f -> %.0f s" % (rows[0][True], rows[1][True], *(sum(float(r["searched_s"]) for r in x) for x in L)))
print("CATALOGUE DIFFERENCES", bad)
