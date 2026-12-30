"""rerun_hours.txt -> rerun_<0..2>.txt ("inst day hh,hh"), about equal estimated CPU, longest first; hours above 2.5e8 events all in list 0 (memory).
usage: py.sh mkrerun.py   (cost model of cpu_est.py, coefficients as printed there 2026-12-30)"""
import collections, csv, glob
C = {"gecam-a": (3.5, .7), "gecam-b": (2.01, .7), "gecam-c": (1.55, .8)}; P = {(r["inst"], r["day"], r["hour"]): r for p in glob.glob("ana/pile2_hits_?.csv") for r in csv.DictReader(open(p))}
D = collections.defaultdict(list); cost = collections.Counter(); big = collections.Counter()
for l in open("rerun_hours.txt"):
    k = tuple(l.split()); r = P[k]; n = float(r["n_events"]) - float(r["ev_in_runs"]); f, a = C[k[0]]; d = k[:2]
    D[d].append(k[2]); cost[d] += f * n / 1e6 * (n / max(float(r["gti_s"]), 30) / 5e4) ** a / 3600; big[d] = max(big[d], float(r["n_events"]))
L = [[], [], []]; S = [0, 0, 0]
for d, c in cost.most_common():
    s = 0 if big[d] > 2.5e8 else S.index(min(S)); L[s].append(d); S[s] += c
for s in range(3):
    with open("rerun_%d.txt" % s, "w") as f: f.writelines("%s %s %s\n" % (*d, ",".join(D[d])) for d in L[s])
    print(s, "days", len(L[s]), "hours", sum(len(D[d]) for d in L[s]), "cpu-h %.1f" % S[s], "max events %.0fM" % (max(big[d] for d in L[s]) / 1e6))
assert sum(len(v) for v in D.values()) == 788
