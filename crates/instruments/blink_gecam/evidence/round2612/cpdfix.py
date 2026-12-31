"""(1) S4 counts with the CPD file of the version rule against the recorded ones, for the hours of ana/cpd_changed.txt. (2) ana/cpdver.csv minus the hours already in a rerun list -> cpdver_0.txt."""
import collections, csv, gzip
import exactcpd as X
from gev import EPOCH
from pilecand import met
w9 = {(r["inst"], r["start"], r["stop"]): r["w9"] for r in csv.DictReader(open("ana/exact.csv"))}; K = {tuple(l.split()) for l in open("ana/cpd_changed.txt")}; W = collections.defaultdict(list); old = {tuple(r[:3]): r for r in csv.reader(open("ana/e12_cpd.csv"))}
cat = {("gecam-" + s, r["start"]): r["tgf"][:10] or "unpublished" for s in "abc" for r in csv.DictReader(gzip.open("ana/e11_%s_catalog.csv.gz" % s, "rt"))}
for s in "abc":
    for i in range(8):
        try: f = gzip.open("ana/e11_%s_%d_rows.csv.gz" % (s, i), "rt")
        except FileNotFoundError: break
        for r in csv.DictReader(f):
            k = ("gecam-" + s, r["start"][:10], r["start"][11:13])
            if k in K and float(r["log10_fa_m"]) <= -3 and float(r["cpd_live"]) > 0 and r["cpd_env"] != "nan": W[k].append({**{c: r[c] for c in ("start", "stop", "delay_us", "bin_us", "n_acd_bg", "live_factor", "cpd_env", "cpd_core")}, "inst": k[0], "w9": w9.get((k[0], r["start"], r["stop"]), "0")})
n = m = z = 0
for k in sorted(W):
    R, err = X.hour((k, W[k]))
    if err: print("ERR", err)
    for a, r in zip(R, W[k]):
        o = old[tuple(a[:3])]; n += 1; d = a[4] != a[5]; m += d; z += a[7] != o[7]; c = cat.get((k[0], r["start"]))
        if c or d and m <= 15: print(k[0], r["start"][:23], "recorded", a[4], "right file", a[5], "| factor before", o[7], "now", a[7], "| env", r["cpd_env"], "core", r["cpd_core"], "| catalogue:", c)
print("candidates", n, "recorded count differs from the right file", m, "factor changes", z)
have = set()
for f in ("rerun_0.txt", "rerun_1.txt", "rerun_2.txt", "gaprun_0.txt", "gaprun_1.txt", "check.txt"):
    for l in open(f): a, b, h = l.split(); have |= {(f != "check.txt", a, b.replace("-", ""), x) for x in h.split(",")}
V = [(r["inst"], r["day"], r["hour"]) for r in csv.DictReader(open("ana/cpdver.csv"))]; L = [v for v in V if (True, *v) not in have]
print("wrong CPD file in the search", len(V), "already in a rerun list", len(V) - len(L), "in the check list", sum((False, *v) in have for v in V)); d = collections.defaultdict(list)
for i, y, h in L: d[(i, "%s-%s-%s" % (y[:4], y[4:6], y[6:]))].append(h)
open("cpdver_0.txt", "w").writelines("%s %s %s\n" % (*k, ",".join(sorted(v))) for k, v in sorted(d.items()))
P = {(r["inst"], r["day"].replace("-", ""), r["hour"]): r for r in csv.DictReader(open("ana/pile0.csv"))}; C = {"gecam-a": (3.5, .7), "gecam-b": (2.01, .7), "gecam-c": (1.55, .8)}; E = [float(P[k]["n_events"]) for k in L if k in P]
print("days", len(d), "hours", len(L), "cpu-h %.1f" % sum(1.35 * C[k[0]][0] * float(P[k]["n_events"]) / 1e6 * (float(P[k]["n_events"]) / max(float(P[k]["gti_s"]), 30) / 5e4) ** C[k[0]][1] / 3600 for k in L if k in P), "largest %.0fM events" % (max(E) / 1e6), "without a GRD file", sum(k not in P for k in L))
