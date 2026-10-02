"""Catalogue counts for SVOM under the proposed selection options (OPEN-QUESTIONS §38-§40).

Selection is the HXMT one (train removal, then fa <= T_direct  OR  (fa <= 1 AND lightning)),
evaluated on a pool JSON written by `blink wwlln`.  Optional cosmic-burst veto: candidates
whose start lies in [t - PRE, t + POST] of a GRM on-board trigger (*_fm names in L2/triggers,
truncated to the second, so +1 s) or of a Fermi-GBM GRB/SGR trigger.

Per option: catalogue size, direct / lightning-only layers, in-coverage direct and associated,
expected false rescues of the lightning-only layer (sum of coincidence probabilities), and
WWLLN association rate by fa shell inside the coverage.

Usage: svom_catalog_options.py <pool.json> <grm_triggers.txt> <fermigtrig.txt> [out_catalog_prefix]
"""
import bisect
import csv
import datetime as dt
import json
import sys

EPOCH = dt.datetime(2017, 1, 1)
PRE, POST = 2.0, 10.0


def met(s):
    s = s.rstrip("Z")
    w, _, f = s.partition(".")
    return (dt.datetime.strptime(w, "%Y-%m-%dT%H:%M:%S") - EPOCH).total_seconds() + (float("0." + f) if f else 0.0)


pool_path, grm_path, fermi_path = sys.argv[1:4]
prefix = sys.argv[4] if len(sys.argv) > 4 else None
pool = json.load(open(pool_path))
trig = []
for line in open(grm_path):
    line = line.strip()
    if line.startswith("tn") and line.endswith("_fm"):
        t = dt.datetime.strptime(line[2:15], "%y%m%d_%H%M%S")
        trig.append(((t - EPOCH).total_seconds(), 1.0, "GRM " + line[:22]))
for line in list(open(fermi_path))[1:]:
    p = [x.strip() for x in line.split("|")]
    if len(p) > 2 and p[2] in ("GRB", "SGR"):
        trig.append((met(p[1]), 0.0, "GBM %s %s" % (p[2], p[0])))
trig.sort()
tt = [x[0] for x in trig]


def veto(t):
    i = bisect.bisect_left(tt, t - POST - 1.0)
    while i < len(trig) and trig[i][0] <= t + PRE:
        a, pad, name = trig[i]
        if a - PRE <= t <= a + POST + pad:
            return name
        i += 1
    return None


rows = []
for x in pool:
    s, L, T = x["signal"], x["lightning"], x["train"]
    rows.append(dict(start=s["start"], fa=s["false_positive_per_year"], count=s["count"],
                     assoc=bool(L["associated"]), cov=bool(L["in_coverage"]),
                     pc=L.get("coincidence_probability") or 0.0, train=bool(T["is_train"]),
                     lon=s["position"]["longitude"], lat=s["position"]["latitude"],
                     veto=veto(met(s["start"]))))
clean = [r for r in rows if not r["train"]]
print("pool %d, trains %d, after train removal %d" % (len(rows), len(rows) - len(clean), len(clean)))

# (name, direct threshold, lightning-layer cap, veto). The lightning-only layer was fa <= 1 on
# the old (P(X > k)) scale; on the corrected scale the same candidates sit up to ~20 (factor
# 16-20 at that end of the pool), so option D restores the old reach of that layer.
options = [("B: fa<=1e-5 (exact, sf fixed)", 1e-5, 1.0, False), ("C: fa<=1e-3", 1e-3, 1.0, False),
           ("C+veto", 1e-3, 1.0, True), ("B+veto", 1e-5, 1.0, True), ("D: fa<=1e-3, lightning layer fa<=20, veto", 1e-3, 20.0, True)]
for name, T, LC, use_veto in options:
    sel = [r for r in clean if (r["fa"] <= T or (r["fa"] <= LC and r["assoc"])) and not (use_veto and r["veto"])]
    vetoed = [r for r in clean if (r["fa"] <= T or (r["fa"] <= LC and r["assoc"])) and use_veto and r["veto"]]
    direct = [r for r in sel if r["fa"] <= T]
    only = [r for r in sel if r["fa"] > T]
    cov_direct = [r for r in direct if r["cov"]]
    resc = sum(r["pc"] for r in clean if r["cov"] and T < r["fa"] <= LC)
    print("\n%s: catalogue %d = direct %d + lightning-only %d; vetoed %d (of which associated %d)" % (
        name, len(sel), len(direct), len(only), len(vetoed), sum(r["assoc"] for r in vetoed)))
    print("   in coverage: direct %d, associated %d (%.3f); expected false rescues %.2f" % (
        len(cov_direct), sum(r["assoc"] for r in cov_direct), sum(r["assoc"] for r in cov_direct) / max(1, len(cov_direct)), resc))
    if prefix:
        tag = name.split(":")[0].replace("+", "_")
        with open("%s_%s.csv" % (prefix, tag), "w") as f:
            w = csv.writer(f)
            w.writerow(["start", "fa", "count", "layer", "associated", "in_coverage", "lon", "lat"])
            for r in sel:
                w.writerow([r["start"], "%.6g" % r["fa"], r["count"], "direct" if r["fa"] <= T else "lightning_only",
                            int(r["assoc"]), int(r["cov"]), "%.4f" % r["lon"], "%.4f" % r["lat"]])
    if use_veto and T == 1e-3 and LC == 1.0:
        for r in vetoed:
            print("     vetoed %s fa=%.2e assoc=%d <- %s" % (r["start"], r["fa"], r["assoc"], r["veto"]))

edges = [0, 1e-8, 1e-5, 1e-3, 1e-2, 1e-1, 1, 20, 1e9]
print("\nWWLLN association by fa shell (in coverage, trains removed):")
for lo, hi in zip(edges[:-1], edges[1:]):
    S = [r for r in clean if r["cov"] and lo < r["fa"] <= hi]
    if S:
        k = sum(r["assoc"] for r in S)
        print("   (%g, %g]: N=%d assoc=%d rate=%.3f chance=%.2f" % (lo, hi, len(S), k, k / len(S), sum(r["pc"] for r in S)))
