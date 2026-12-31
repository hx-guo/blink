"""Hours to search again because the search read another file than the version rule gives. usage: py.sh mkfilererun.py <audit csv> <poscheck csv> [queue]
In: wrong GRD or CPD file, another version of the position file, and hours with position rows of impossible radius where a candidate of fa_m <= 1e-2 changes
its position. Out: hours already in a rerun list, and the other hours with such rows (poscheck.py: no candidate changes). At most 150 CPU hours are queued."""
import collections, csv, glob, os, sys
R = list(csv.DictReader(open(sys.argv[1]))); P = {(r["inst"], r["day"].replace("-", ""), r["hour"]): r for r in csv.DictReader(open("ana/pile0.csv"))}; K = {"gecam-a": (3.5, .7), "gecam-b": (2.01, .7), "gecam-c": (1.55, .8)}
def cost(k): p = P[k]; a, b = K[k[0]]; n = max(float(p["n_events"]), 0); return 1.35 * a * n / 1e6 * (n / max(float(p["gti_s"]), 30) / 5e4) ** b / 3600
have = set()
for f in ["rerun_0.txt", "rerun_1.txt", "rerun_2.txt", "gaprun_0.txt", "gaprun_1.txt", "cpdver_0.txt"]:
    for l in open(f): i, d, h = l.split(); have |= {(i, d.replace("-", ""), x) for x in h.split(",")}
move = {(r["inst"], r["start"][:10].replace("-", ""), r["start"][11:13]) for r in csv.DictReader(open(sys.argv[2])) if r["what"] in ("good now, bad before", "moved") or r["what"].endswith("good before")}
why = {}; n = collections.Counter(); left = collections.Counter()
for r in R:
    k = (r["inst"], r["day"], r["hour"]); w = [c for c, x in (("grd", r["grd_ok"] == "0"), ("cpd", r["cpd_ok"] == "0"), ("position version", r["pos_ok"] == "0" and "raw" not in r["match"]), ("position rows, candidate moves", k in move)) if x]
    if r["error"]: left[r["inst"], "ERROR " + r["error"][:40]] += 1
    if not w:
        if r["pos_ok"] == "0": left[r["inst"], "bad position rows, nothing changes"] += 1
        continue
    for c in w: n[r["inst"], c, "listed before" if k in have else "new"] += 1
    if k not in have: why[k] = w
for x in (n, left): [print(*k, v) for k, v in sorted(x.items())]
d = collections.defaultdict(list)
for k in sorted(why): d[k[:2]].append(k[2])
C = {x: sum(cost((*x, h)) for h in v) for x, v in d.items()}; tot = sum(C.values()); m = max(1, min(3, round(tot / 18 + .5))); S = [[] for _ in range(m)]; T = [0.] * m
for x in sorted(C, key=lambda x: -C[x]): i = T.index(min(T)); T[i] += C[x]; S[i].append(x)
print("new hours", len(why), "days", len(d), "cpu-h %.1f" % tot, "largest hour %.0fM events" % (max([float(P[k]["n_events"]) for k in why] or [0]) / 1e6), "jobs", ["%.1f" % t for t in T])
if sys.argv[3:] == ["queue"] and why and not glob.glob("left_v1*.txt"):
    if tot > 150: sys.exit("NOT QUEUED, over 150 CPU hours")
    o = open("todo.txt", "a"); D = os.getcwd() + "/"
    for i, s in enumerate(S):
        t = "v1" + "abc"[i]; open("left_%s.txt" % t, "w").writelines("%s %s-%s-%s %s\n" % (x[0], x[1][:4], x[1][4:6], x[1][6:], ",".join(d[x])) for x in s)
        o.write("41000 1 rerun_%s rerun_hours.sh %sbin/blink_w9 %sleft_%s.txt 0 1 %s\n" % (t, D, D, t, t))
    print("QUEUED", m)
