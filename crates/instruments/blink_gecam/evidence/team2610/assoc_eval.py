"""Join selection CSV with assoc.csv; report association fraction vs chance per group.
usage: assoc_eval.py <selection.csv> <assoc.csv> [label]
Purity estimate: (f_assoc - f_chance) / (f_ref - f_chance), f_ref = association fraction of
true TGFs (published B TGFs in the same file, rows with tgf != '') when present, else given by env F_REF.
"""
import csv
import os
import sys

import numpy as np

sel = list(csv.DictReader(open(sys.argv[1])))
asc = {r["start"]: r for r in csv.DictReader(open(sys.argv[2]))}
lab = sys.argv[3] if len(sys.argv) > 3 else ""
A, P, T, F, C = [], [], [], [], []
for r in sel:
    a = asc.get(r["start"])
    if a is None or a["in_coverage"] in ("False", "false"):
        continue
    A.append(int(a["associated"]))
    P.append(float(a["coincidence_probability"]) if a["coincidence_probability"] not in ("", "None") else np.nan)
    T.append(r.get("tgf", "") != "")
    F.append(float(r["fa_m"]))
    C.append(float(r["count"]))
A, P, T, F, C = map(np.array, (A, P, T, F, C))
print("%s in coverage %d" % (lab, len(A)))


def grp(name, m):
    if m.sum() == 0:
        return
    k, e = A[m].sum(), np.nansum(P[m])
    print("  %-34s n %5d  assoc %4d (%.1f%%)  chance %.1f (%.1f%%)  excess %.1f" % (
        name, m.sum(), k, 100 * k / m.sum(), e, 100 * e / m.sum(), k - e))
    return k / m.sum(), e / m.sum()


grp("all", np.ones(len(A), bool))
ref = grp("published TGF windows", T)
grp("other (not published)", ~T)
for lo, hi in ((1e-300, 1e-10), (1e-10, 1e-5), (1e-5, 1e-3), (1e-3, 1e-2), (1e-2, 1.01)):
    grp("other, fa_m in [%g, %g)" % (lo, hi), ~T & (F >= lo) & (F < hi))
for lo, hi in ((0, 20), (20, 30), (30, 60), (60, 1e9)):
    grp("other, count in [%d, %d)" % (lo, hi), ~T & (C >= lo) & (C < hi))
f_ref = float(os.environ.get("F_REF", "nan"))
if ref is not None:
    f_ref = ref[0]
o = ~T
if o.sum() and np.isfinite(f_ref):
    fa, fc = A[o].mean(), np.nanmean(P[o])
    print("  purity estimate (other): (%.3f - %.3f) / (%.3f - %.3f) = %.2f" % (fa, fc, f_ref, fc, (fa - fc) / (f_ref - fc)))
