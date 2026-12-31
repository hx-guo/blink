"""The sample of check.txt was drawn from all hours with empty seconds; most of those of GECAM-C are files without events, which no version of the program searches.
Second sample (check2.txt, seed 20261231) from the hours that run_v4 did search, filled up to 50 searched hours per satellite. usage: py.sh check2.py <gap csv>
Also: empty seconds by what run_v4 did with the hour (only searched hours count in the live time)."""
import collections, csv, glob, json, random, sys
from concurrent.futures import ThreadPoolExecutor
V4 = "/scratchfs2/gecam/guohx/team2610/gecam/run_v4/"; P = {(r["inst"], r["day"], r["hour"]): r for r in csv.DictReader(open("ana/pile0.csv"))}
G = [r for r in csv.DictReader(open(sys.argv[1])) if float(r["empty_hour"] or 0) > 0]; F = sorted(glob.glob(V4 + "gecam-*/*/*_hours.json"))
def rd(f): j = json.load(open(f)); return [((f.split("/")[-3], j["date"], "%02d" % u["hour"]), (u["status"], u.get("reason"), u.get("searched_seconds", 0))) for u in j["hours"]]
with ThreadPoolExecutor(8) as p: S = dict(x for y in p.map(rd, F) for x in y)
def L(*f): return {(i, d, h) for q in f for i, d, H in (l.split() for l in open(q)) for h in H.split(",")}
K = L("gaprun_0.txt", "gaprun_1.txt"); C = L("check.txt"); rng = random.Random(20261231); out = collections.defaultdict(list); cost = 0; A = {"gecam-a": (3.5, .7), "gecam-b": (2.01, .7), "gecam-c": (1.55, .8)}
for s in ("gecam-a", "gecam-b", "gecam-c"):
    n = collections.Counter(); e = collections.Counter()
    for r in G:
        if r["inst"] == s: k = S.get((s, r["day"], r["hour"]), ("not in run_v4", None, 0))[:2]; n[k] += 1; e[k] += float(r["empty_hour"])
    print(s, "hours with empty seconds", dict(n), "| empty seconds", {k: round(v) for k, v in e.items()}, "| searched s in run_v4 %.0f" % sum(v[2] for k, v in S.items() if k[0] == s))
    pool = sorted(k for k in {(r["inst"], r["day"], r["hour"]) for r in G if r["inst"] == s} if S.get(k, ("",))[0] == "searched" and k not in K and k not in C); have = sum(S.get(k, ("",))[0] == "searched" for k in C if k[0] == s); t = rng.sample(pool, min(max(0, 50 - have), len(pool)))
    c = 0
    for k in t: r = P[k]; m = max(float(r["n_events"]), 0); c += 1.35 * A[s][0] * m / 1e6 * (m / max(float(r["gti_s"]), 30) / 5e4) ** A[s][1] / 3600; out[k[:2]].append(k[2])
    cost += c; print("  searched hours in check.txt", have, "pool", len(pool), "drawn", len(t), "cpu-h %.1f" % c, "largest %.0fM" % (max([float(P[k]["n_events"]) for k in t] or [0]) / 1e6))
open("check2.txt", "w").writelines("%s %s %s\n" % (*k, ",".join(sorted(v))) for k, v in sorted(out.items())); print("days", len(out), "cpu-h %.1f" % cost)
