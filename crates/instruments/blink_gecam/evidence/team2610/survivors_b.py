"""Catalog days of GECAM-B: full pool rows with bin_us >= 10, particle tests, then the
chain; write survivors (fa <= FA_MAX) with all features and whether they sit in a
published TGF's [UT-1, UT+3] ms window. Also per-TGF: does ANY candidate in its window
survive each chain stage (completeness definition used for the catalog).

usage: survivors_b.py <run> <catalog> <out_prefix> [FA_MAX=1]
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gecam_lib import iso_to_unix, read_pool, particle_tests  # noqa: E402

run, catalog, out = sys.argv[1:4]
FA_MAX = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
LO, HI = -1e-3, 3e-3
cat = list(csv.DictReader(open(catalog)))
by_day = {}
for c in cat:
    by_day.setdefault(c["UT"][:10], []).append(c)

stages = ["bin10", "p3", "pcpd", "p2", "fa1", "fa1e-5"]
tgf_stage = {}
surv = []
seconds = 0.0
n_bin = 0
for day, entries in sorted(by_day.items()):
    y, m, d = day.split("-")
    h = os.path.join(run, "gecam-b", y, "%s%s%s_hours.json" % (y, m, d))
    if not os.path.exists(h):
        continue
    seconds += json.load(open(h))["searched_seconds"]
    D = read_pool(h.replace("_hours.json", "_pool.csv.gz"), keep=lambda r: float(r["bin_us"]) >= 10)
    n_bin += len(D["fa"])
    if len(D["fa"]) == 0:
        continue
    e2, e3, p3, ce, pc = particle_tests(D)
    D["exp3"], D["p3"], D["cpd_exp"], D["p_cpd"] = e3, p3, ce, pc
    t0 = np.array([iso_to_unix(s) for s in D["start"]]) + D["delay_us"] * 1e-6
    ok_p3 = p3 >= 1e-3
    ok_cpd = ~(pc < 1e-3)
    s1 = ok_p3
    s2 = s1 & ok_cpd
    s2b = s2 & (D["p2"] >= 1e-3)
    s3 = s2b & (D["fa"] <= 1)
    s4 = s3 & (D["fa"] <= 1e-5)
    tgf_of = np.full(len(t0), "", dtype=object)
    for c in entries:
        ut = iso_to_unix(c["UT"])
        w = (t0 >= ut + LO) & (t0 <= ut + HI)
        tgf_of[w] = c["UT"]
        tgf_stage[c["UT"]] = [bool(w.any()), bool((w & s1).any()), bool((w & s2).any()), bool((w & s2b).any()), bool((w & s3).any()),
                              bool((w & s4).any())]
    keep = s2 & (D["fa"] <= FA_MAX)
    for i in np.flatnonzero(keep):
        r = {k: D[k][i] for k in D if k not in ("start", "stop")}
        r["start"] = D["start"][i]
        r["stop"] = D["stop"][i]
        r["tgf"] = tgf_of[i]
        surv.append(r)

print("days %d, seconds %.0f, rows bin>=10us %d" % (len({u[:10] for u in tgf_stage}), seconds, n_bin))
N = len(tgf_stage)
arr = np.array(list(tgf_stage.values()))
for j, s in enumerate(stages):
    print("TGFs with >=1 candidate surviving %-8s %d/%d" % (s, arr[:, j].sum(), N))
keys = ["start", "stop", "tgf"] + sorted(k for k in surv[0] if k not in ("start", "stop", "tgf")) if surv else []
with open(out + "_survivors.csv", "w") as f:
    w = csv.DictWriter(f, keys)
    w.writeheader()
    w.writerows(surv)
S = np.array([r["fa"] for r in surv])
T = np.array([r["tgf"] != "" for r in surv])
P2 = np.array([r["p2"] for r in surv]) >= 1e-3
for fa in (1, 1e-2, 1e-3, 1e-5, 1e-7, 1e-10):
    m = S <= fa
    print("survivors fa<=%-7g %6d  in TGF windows %4d  rate %.2f /day | +p2: %6d  TGF-window %4d  rate %.2f /day" % (
        fa, m.sum(), (m & T).sum(), m.sum() / seconds * 86400, (m & P2).sum(), (m & P2 & T).sum(), (m & P2).sum() / seconds * 86400))
json.dump(tgf_stage, open(out + "_tgf_stages.json", "w"))
