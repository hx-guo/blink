"""Lists of the hours to search again because of gaps, a random check sample, and the CPU estimate. usage: py.sh mkgaprerun.py <gap csv> <candgap csv>
gaprun_<0,1>.txt = every hour with a candidate next to a gap. check.txt = 50 hours per satellite drawn (seed 20261231) from the hours with seconds the reader
would cut and no such candidate; written before anything is searched. Cost model of cpu_est.py, times 1.35 as measured on A 2025-12-27.
At most 150 CPU hours in all: writes todo_add.txt; otherwise only the numbers."""
import collections, csv, os, random, sys
C = {"gecam-a": (3.5, .7), "gecam-b": (2.01, .7), "gecam-c": (1.55, .8)}; P = {(r["inst"], r["day"], r["hour"]): r for r in csv.DictReader(open("ana/pile0.csv"))}
def cost(k): r = P[k]; n = max(float(r["n_events"]), 0); f, a = C[k[0]]; return 1.35 * f * n / 1e6 * (n / max(float(r["gti_s"]), 30) / 5e4) ** a / 3600
G = [r for r in csv.DictReader(open(sys.argv[1]))]; err = [r for r in G if r["error"] not in ("", "no GTI")]   # no GTI: no live time and no candidates (gaperr.py)
E = sorted((r["inst"], r["day"], r["hour"]) for r in G if float(r["empty_hour"] or 0) > 0); K = sorted({(r["inst"], r["day"], r["hour"]) for r in csv.DictReader(open(sys.argv[2]))})
print("scanned", len(G), "errors", len(err), [(r["inst"], r["day"], r["hour"], r["error"]) for r in err][:10])
rng = random.Random(20261231); S = []
for s in ("gecam-a", "gecam-b", "gecam-c"):
    q = [k for k in E if k[0] == s and k not in set(K)]; t = rng.sample(q, min(50, len(q))); S += t; g = [r for r in G if r["inst"] == s]
    print(s, "hours %d, with empty seconds %d, seconds %.0f of GTI %.0f | rerun hours %d cpu-h %.1f | pool for the check %d, drawn %d cpu-h %.1f" % (len(g), sum(k[0] == s for k in E), sum(float(r["empty_hour"] or 0) for r in g), sum(float(r["gti_s"]) for r in g), sum(k[0] == s for k in K), sum(cost(k) for k in K if k[0] == s), len(q), len(t), sum(map(cost, t))))
def write(name, L):
    d = collections.defaultdict(list)
    for k in sorted(L): d[k[:2]].append(k[2])
    with open(name, "w") as f: f.writelines("%s %s %s\n" % (*k, ",".join(v)) for k, v in sorted(d.items(), key=lambda x: -sum(cost((*x[0], h)) for h in x[1])))
d = collections.defaultdict(float)
for k in K: d[k[:2]] += cost(k)
L = [[], []]; T = [0, 0]
for k, c in sorted(d.items(), key=lambda x: -x[1]): i = T.index(min(T)); T[i] += c; L[i] += [q for q in K if q[:2] == k]
for i in (0, 1): write("gaprun_%d.txt" % i, L[i])
write("check.txt", S); tot = sum(map(cost, K)) + sum(map(cost, S)); big = max((float(P[k]["n_events"]) for k in K + S), default=0)
print("total cpu-h %.1f, largest hour %.0fM events, longest %.1f h" % (tot, big / 1e6, max(map(cost, K + S), default=0)))
if tot <= 150 and len(err) < 20 and not os.path.exists("todo_add.txt"):
    R = os.getcwd() + "/"; mem = 41000 if big > 2.5e8 else 24000; B = R + "bin/blink_w9"
    open("todo_add.txt", "w").write("20000 1 check check_hours.sh %s %scheck.txt 0 1 c0\n" % (B, R) + "".join("%d 1 gaprun%d rerun_hours.sh %s %sgaprun_%d.txt 0 1 g%d\n" % (mem, i, B, R, i, i) for i in (0, 1))); print("QUEUE")
else: print("NOT QUEUED")
