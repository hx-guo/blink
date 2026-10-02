"""Summarise chain.py outputs (one or several worker shards).

usage: summ_chain.py <out_prefix_glob>   e.g. 'ana/b_cat_*'
"""
import csv
import glob
import gzip
import json
import sys

import numpy as np

pre = sys.argv[1]
secs = 0.0
npool = nbin = 0
for f in glob.glob(pre + "_ledger.csv"):
    for r in csv.DictReader(open(f)):
        secs += float(r["searched_s"])
        npool += int(r["n_pool"])
        nbin += int(r["n_bin"])
tgf = {}
for f in glob.glob(pre + "_tgf.json"):
    tgf.update(json.load(open(f)))
cols = None
data = {}
for f in glob.glob(pre + "_rows.csv.gz"):
    with gzip.open(f, "rt") as fh:
        r = csv.reader(fh)
        hdr = next(r, None)
        if hdr is None:
            continue
        if cols is None:
            cols = hdr
            data = {c: [] for c in cols}
        for row in r:
            for c, v in zip(cols, row):
                data[c].append(v)
D = {c: (np.array(v, dtype=object) if c in ("start", "stop", "tgf") else np.array(v, float)) for c, v in data.items()}
day = secs / 86400
print("exposure %.1f d, pool %d (%.2f/s), bin>=10us %d" % (day, npool, npool / max(secs, 1), nbin))
if tgf:
    S = np.array([v["stage"] for v in tgf.values()])
    names = ["any cand", "particle ok", "+fa_m<=1", "+fa_m<=1e-3", "+fa_m<=1e-5", "part ok+fa<=1e-5"]
    for j, nme in enumerate(names):
        print("truth recovered %-18s %d/%d" % (nme, S[:, j].sum(), len(S)))
part = (D["p3"] >= 1e-3) & ~(D["p_cpd"] < 1e-3) & (D["p2"] >= 1e-3)
intgf = D["tgf"] != ""
print("\nfa_m thr | particle-ok rows  /day  in-TGF-window || fa (search) same thr")
for thr in (1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-7, 1e-10):
    m = part & (D["fa_m"] <= thr)
    m2 = part & (D["fa"] <= thr)
    print("%-8g | %7d %8.2f %4d || %7d %8.2f %4d" % (thr, m.sum(), m.sum() / day, (m & intgf).sum(),
          m2.sum(), m2.sum() / day, (m2 & intgf).sum()))
m = part & (D["fa_m"] <= 1e-3)
for k in ("count", "bin_us", "n_core_m150", "lam_m", "hf", "n_det_hit", "cpd_core", "lat"):
    a, b = D[k][m & intgf], D[k][m & ~intgf]
    pa = np.round(np.nanpercentile(a, [5, 50, 95]), 3) if len(a) else "-"
    pb = np.round(np.nanpercentile(b, [5, 50, 95]), 3) if len(b) else "-"
    print("%-12s in-TGF %s  other %s" % (k, pa, pb))
