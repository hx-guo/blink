"""How many SVOM candidates fall near GRM's own triggers / Fermi-GBM triggers (cosmic-burst veto study).

Inputs: pool CSV (start, fa, fa_v8, assoc, in_cov, is_train, ...), the list of GRM L2 trigger
directory names (tnYYMMDD_HHMMSS_{fm,gm}; fm = on-board, gm = ground), and the Fermi GBM
trigger table (pipe-separated; trigger_type GRB/SGR/TGF/...).
Window: candidate in [trigger - PRE, trigger + POST]; GRM trigger names are truncated to the
second, so the window is padded by 1 s on the late side.
Chance expectation: same count with every trigger list shifted by +-SHIFTS seconds.

Usage: svom_trigger_veto.py <pool.csv> <grm_triggers.txt> <fermigtrig.txt> [PRE POST]
"""
import bisect
import csv
import datetime as dt
import sys

import numpy as np

EPOCH = dt.datetime(2017, 1, 1)


def ts(s):
    s = s.rstrip("Z")
    w, _, f = s.partition(".")
    t = dt.datetime.strptime(w, "%Y-%m-%dT%H:%M:%S")
    return (t - EPOCH).total_seconds() + (float("0." + f) if f else 0.0)


pool, grm, fermi = sys.argv[1:4]
PRE = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
POST = float(sys.argv[5]) if len(sys.argv) > 5 else 10.0

trig = {"GRM fm": [], "GRM gm": []}
for line in open(grm):
    line = line.strip()
    if not line.startswith("tn"):
        continue
    t = dt.datetime.strptime(line[2:15], "%y%m%d_%H%M%S")
    trig["GRM " + line[-2:]].append((t - EPOCH).total_seconds())
for line in list(open(fermi))[1:]:
    p = [x.strip() for x in line.split("|")]
    if len(p) < 3 or p[2] not in ("GRB", "SGR", "TGF"):
        continue
    trig.setdefault("GBM " + p[2], []).append(ts(p[1]))
trig = {k: np.sort(np.array(v)) for k, v in trig.items()}
print({k: len(v) for k, v in trig.items()})

rows = [r for r in csv.DictReader(open(pool))]
for r in rows:
    r["t"] = ts(r["start"])
    r["fa_v8"] = float(r["fa_v8"])
    r["fa"] = float(r["fa"])


def hit(arr, t, shift=0.0):
    pad = 1.0 if arr is trig["GRM fm"] or arr is trig["GRM gm"] else 0.0
    lo, hi = t - POST - pad - shift, t + PRE - shift
    i = bisect.bisect_left(arr, lo)
    return i < len(arr) and arr[i] <= hi


groups = {
    "v8 catalog (950)": [r for r in rows if r["is_train"] == "0" and (r["fa_v8"] <= 1e-5 or (r["fa_v8"] <= 1 and r["assoc"] == "1"))],
    "v8 lightning-confirmed (83)": [r for r in rows if r["is_train"] == "0" and r["fa_v8"] <= 1e-5 and r["assoc"] == "1"],
    "corrected fa<=1e-2 not in v8 catalog": [r for r in rows if r["is_train"] == "0" and r["fa"] <= 1e-2 and not (r["fa_v8"] <= 1e-5 or (r["fa_v8"] <= 1 and r["assoc"] == "1"))],
    "fa_v8>1 pool (background)": [r for r in rows if r["is_train"] == "0" and r["fa_v8"] > 1],
    "trains (is_train=1)": [r for r in rows if r["is_train"] == "1"],
}
SHIFTS = [s for s in range(-600, 601, 37) if abs(s) > 60]
for name, G in groups.items():
    parts = []
    for lab, arr in trig.items():
        n = sum(hit(arr, r["t"]) for r in G)
        ch = np.mean([sum(hit(arr, r["t"], s) for r in G) for s in SHIFTS])
        parts.append("%s %d (chance %.2f)" % (lab, n, ch))
    print("%-40s N=%5d | %s" % (name, len(G), " | ".join(parts)))
    if "catalog" in name or "confirmed" in name:
        for r in G:
            labs = [lab for lab, arr in trig.items() if hit(arr, r["t"])]
            if labs and labs != ["GBM TGF"]:
                print("    %s fa_v8=%.2e assoc=%s in_cov=%s  <- %s" % (r["start"], r["fa_v8"], r["assoc"], r["in_cov"], ",".join(labs)))
