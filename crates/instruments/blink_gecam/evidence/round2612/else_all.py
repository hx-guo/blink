"""Every candidate that vanished away from a removed second: next to a gap (+-1 s), without a valid position, or unexplained. usage: py.sh else_all.py <..._else.csv>"""
import collections, csv, sys
from concurrent.futures import ThreadPoolExecutor
from gapscan import one
from gev import EPOCH
from pilecand import met
F = {(r["inst"], r["day"], r["hour"]): r["file"] for r in csv.DictReader(open("ana/pile0.csv"))}; R = [r for r in csv.DictReader(open(sys.argv[1]))]
K = sorted({(r["inst"], "%s-%s-%s" % (r["day"][:4], r["day"][4:6], r["day"][6:]), r["hour"]) for r in R})
with ThreadPoolExecutor(8) as p: G = dict(zip(K, p.map(one, [(*k, F[k]) for k in K])))
c = collections.Counter(); left = []
for r in R:
    k = (r["inst"], "%s-%s-%s" % (r["day"][:4], r["day"][4:6], r["day"][6:]), r["hour"]); g = [tuple(map(float, x.split(":"))) for x in G[k][7].split(";") if x]; a, b = met(r["start"], EPOCH[k[0][-1]]), met(r["stop"], EPOCH[k[0][-1]])
    alt = float(r["alt_km"] or 0); w = "no valid position" if not 100 < alt < 900 else "next to a gap" if any(q > a - 1 and p < b + 1 for p, q in g) else "unexplained"; c[(k[0], w)] += 1
    if w == "unexplained": left.append((*k, r["start"], r["bin_us"], r["fa"], min((max(p - b, a - q) for p, q in g), default=None)))
print("candidates", len(R), "hours", len(K)); print(*sorted(c.items()), sep="\n"); print(collections.Counter(x[:3] for x in left)); print(*left[:30], sep="\n")
