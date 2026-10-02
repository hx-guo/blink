"""From chain.py rows: derive the cleaned set and a control set for WWLLN.

cleaned: fa_m <= FAM_SEL & CPD test (vs true-TGF CPD/GRD response R_TGF) & isolated
         (<= 1 other row with fa_m <= 1e-2 within +-10 s)
control: rows with 0.1 < fa_m <= 1 (not significant under the cluster null), same days
Writes <out>_clean.csv, <out>_control.csv (pool columns + derived), prints counts.

usage: select_clean.py <rows_prefix_glob> <out> <R_TGF or nan> [FAM_SEL=1e-2]
"""
import csv
import glob
import gzip
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gecam_lib import iso_to_unix, poisson_sf_ge  # noqa: E402

pre, out, r_tgf = sys.argv[1], sys.argv[2], float(sys.argv[3])
FAM_SEL = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-2
rows, hdr = [], None
for f in sorted(glob.glob(pre + "_rows.csv.gz")):
    with gzip.open(f, "rt") as fh:
        r = csv.reader(fh)
        h = next(r, None)
        if h is None:
            continue
        hdr = h
        rows.extend(r)
ix = {c: i for i, c in enumerate(hdr)}
g = lambda c: np.array([float(x[ix[c]]) for x in rows])
fa_m, n_core, cpd = g("fa_m"), g("n_core"), g("cpd_core")
t0 = np.array([iso_to_unix(x[ix["start"]]) for x in rows]) + g("delay_us") * 1e-6
if np.isfinite(r_tgf):
    p = np.array([poisson_sf_ge(c, r_tgf * n) if np.isfinite(c) else 1.0 for c, n in zip(cpd, n_core)])
else:
    p = np.ones(len(rows))
cpd_ok = p >= 1e-3
ref = np.sort(t0[fa_m <= 1e-2])
nb10 = np.searchsorted(ref, t0 + 10) - np.searchsorted(ref, t0 - 10) - (fa_m <= 1e-2)
clean = (fa_m <= FAM_SEL) & cpd_ok & (nb10 <= 1)
control = (fa_m > 0.1) & (fa_m <= 1)
extra = {"p_cpd_tgf": p, "nb10": nb10}
for name, m in (("clean", clean), ("control", control)):
    with open("%s_%s.csv" % (out, name), "w") as f:
        w = csv.writer(f)
        w.writerow(hdr + list(extra))
        for i in np.flatnonzero(m):
            w.writerow(rows[i] + ["%.4g" % extra[k][i] for k in extra])
    print(name, int(m.sum()))
print("rows", len(rows), "cpd_ok", int(cpd_ok.sum()), "isolated", int((nb10 <= 1).sum()))
