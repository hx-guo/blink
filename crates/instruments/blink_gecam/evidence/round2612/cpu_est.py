"""CPU of a search hour from its events and live time, fitted on finished days, and the total for the rerun list. usage: py.sh cpu_est.py"""
import collections, csv, glob, json, re, tarfile
import numpy as np
P = collections.defaultdict(list); P0 = {}
for r in csv.DictReader(open("ana/pile0.csv")):
    P[(r["inst"], r["day"].replace("-", ""))].append(r); P0[(r["inst"], r["day"], r["hour"])] = r
H, Y, I = [], [], []
for i in ("gecam-a", "gecam-b", "gecam-c"):
    with tarfile.open("run_w1/%s/bundle_main.tar" % i) as t:
        N = set(t.getnames())
        for m in N:
            if not m.endswith("/time.txt"): continue
            d = m.split("/")[0]; q = P.get((i, d))
            if not q or any(int(r["hits"]) > 0 for r in q) or d + "/skipped_hours.txt" in N: continue
            g = re.search(r"([\d.]+) cpu-s", t.extractfile(m).read().decode())
            if not g: continue
            n = np.array([float(r["n_events"]) for r in q]); s = np.array([max(float(r["gti_s"]), 30) for r in q]); H.append((n, s)); Y.append(float(g[1])); I.append(i)
Y, I = np.array(Y), np.array(I); print("days", len(Y), collections.Counter(I))
# per satellite: day CPU = f * sum over hours of N * (N / live)^a ; a from the best log scatter, f from the ratio of totals; f by bootstrap
rng = np.random.default_rng(1); C = {}; F = {}
for i in sorted(set(I)):
    D = [(H[k], Y[k]) for k in range(len(Y)) if I[k] == i]; best = None
    for a in np.arange(0, 3.01, .1):
        m = np.array([(n / 1e6 * (n / s / 5e4) ** a).sum() for (n, s), _ in D]); y = np.array([v for _, v in D]); q = np.log(y / m).std()
        if best is None or q < best[0]: best = (q, a, m, y)
    q, a, m, y = best; b = [y[k].sum() / m[k].sum() for k in (rng.integers(0, len(y), len(y)) for _ in range(500))]; C[i] = (y.sum() / m.sum(), a); F[i] = np.percentile(b, [2.5, 97.5]) / C[i][0]
    print(i, "days", len(y), "power %.1f" % a, "f %.3g cpu-s per 1e6 events at 5e4/s" % C[i][0], "relative range of f", F[i].round(2), "log scatter %.2f" % q)
cost = lambda i, n, g: C[i][0] * n / 1e6 * (n / g / 5e4) ** C[i][1]
for i, d, h, true in (("gecam-a", "2025-12-27", "18", None), ("gecam-a", "2025-12-27", "19", "both 3640"), ("gecam-b", "2025-07-08", "06", "about 40")):
    r = [r for p in glob.glob("ana/pile2_hits_?.csv") for r in csv.DictReader(open(p)) if (r["inst"], r["day"], r["hour"]) == (i, d, h)][0]; print("  check", d, h, "model %.0f s, measured" % cost(i, float(r["n_events"]) - float(r["ev_in_runs"]), float(r["gti_s"])), true)
T = {l.split()[0] + " " + l.split()[1] for g in "smlxah" for l in open("tasks_%s.txt" % g)}; R = [r for p in glob.glob("ana/pile2_hits_?.csv") for r in csv.DictReader(open(p))]
S = collections.defaultdict(lambda: [0, 0., 0., 0., 0.]); top = []; seen = set()
with open("rerun_hours.txt", "w") as f:
    for r in sorted(R, key=lambda r: (r["inst"], r["day"], r["hour"])):
        if float(r["ev_in_runs"] or 0) == 0: continue
        n = float(r["n_events"]) - float(r["ev_in_runs"]); g = max(float(r["gti_s"]), 30); c = cost(r["inst"], n, g)
        f.write("%s %s %s\n" % (r["inst"], r["day"], r["hour"])); top.append((c / 3600, r["inst"], r["day"], r["hour"]))
        for k in ((r["inst"], "backlog" if r["inst"] + " " + r["day"] in T else "run_v4"), ("all", "")):
            s = S[k]; s[0] += 1; s[1] += c / 3600; s[2] += float(r["bad_live_s"]); s[3] += float(r["gti_s"]); s[4] += float(r["ev_in_runs"])
for k, s in sorted(S.items()): print(k, "hours %d cpu-h %.1f lost live %.0f s of %.0f s, events %.3g" % tuple(s))
print("days", len({x[1:3] for x in top}), "longest", sorted(top, reverse=True)[:8])
