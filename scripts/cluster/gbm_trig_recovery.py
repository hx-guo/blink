"""Recovery of GBM on-board TGF triggers (HEASARC fermigtrig, type TGF) by our search,
per period — the same bright-end external truth inside and outside the published
catalogue's coverage, so a drop outside coverage would show up here.

A trigger at T is recovered when one of our candidates peaks in [T-17 ms, T+1 ms]
(trigger lag calibrated against the offline catalogue).  Denominator: TGF triggers on
days that produced search seconds.

Usage: python gbm_trig_recovery.py <fermigtrig.txt> <feat_dir_or_csv> <data_dir> <from> <to> [L_us]
  feat: per-candidate features (needs start, peak_met, fa, pair_dt_us)
"""
import csv
import glob
import json
import os
import sys

import numpy as np

from gbm_trig_match import load_triggers


def main(trig, feat, data_dir, d0, d1, L="1000"):
    L = float(L)
    rows = []
    files = sorted(glob.glob(os.path.join(feat, "*.csv"))) if os.path.isdir(feat) else [feat]
    for fn in files:
        rows += list(csv.DictReader(open(fn)))
    days = set()
    for f in glob.glob(os.path.join(data_dir, "Fermi_GBM", "*", "*", "*_hours.json")):
        h = json.load(open(f))
        if d0 <= h["date"] <= d1 and h.get("searched_seconds", 0) > 0:
            days.add(h["date"])
    pk = np.array([float(r["peak_met"]) for r in rows])
    order = np.argsort(pk)
    pk = pk[order]
    rows = [rows[i] for i in order]
    fa = np.array([float(r["fa"]) for r in rows])
    pdt = np.array([float(r["pair_dt_us"]) if r.get("pair_dt_us") not in (None, "", "nan") else np.nan for r in rows])
    pair = np.isfinite(pdt) & (pdt <= L)
    n = found = sig = sig3 = 0
    for T, typ, name in load_triggers(trig):
        if typ != "TGF":
            continue
        # trigger date from MET is not needed: use the trigger name bnYYMMDD
        day = "20%s-%s-%s" % (name[2:4], name[4:6], name[6:8])
        if not (d0 <= day <= d1) or day not in days:
            continue
        n += 1
        lo, hi = np.searchsorted(pk, T - 0.017), np.searchsorted(pk, T + 0.001, "right")
        if hi > lo:
            found += 1
            best = lo + int(np.argmin(fa[lo:hi]))
            if fa[best] <= 1e-5 and not pair[best]:
                sig += 1
            if fa[best] <= 1e-3 and not pair[best]:
                sig3 += 1
    print(f"{d0}..{d1}: searched days {len(days)}, TGF triggers on them {n}: found {found} "
          f"({100*found/max(n,1):.1f}%), fa<=1e-5 & no pair {sig} ({100*sig/max(n,1):.1f}%), "
          f"fa<=1e-3 & no pair {sig3} ({100*sig3/max(n,1):.1f}%)")


if __name__ == "__main__":
    main(*sys.argv[1:])
