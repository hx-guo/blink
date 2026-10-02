"""Join everything known per GBM candidate into one table and compare populations.

Inputs (all keyed by candidate `start` string, exact):
  <ours.csv>      from gbm_truth_eval.py (in_cat, cat_id, peak, fa, ...); for years
                  outside the catalogue pass the same file layout with in_cat empty
  <feat_dir>      per-day CSVs from gbm_features.py
  <tgfs.json>     from `blink wwlln` (associated, coincidence_probability, train)
  [trig.csv]      from gbm_trig_match.py (trig_tgf, trig_other)

Groups:
  CAT   significant (fa <= 1e-5) and matched to the published catalogue  (truth)
  EXTRA significant, not in the catalogue
  NEG   1e-3 < fa <= 1 (sub-threshold negative control)
  BG    fa > 1

Prints, for each feature, the percentiles per group, and the WWLLN association
rate with its chance expectation (sum of coincidence probabilities) per group.
Writes the joined table to <out.csv>.

Usage: python gbm_populations.py <ours.csv> <feat_dir> <tgfs.json> <out.csv> [trig.csv]
"""
import csv
import glob
import json
import os
import sys

import numpy as np

FEATS = ["count", "bin_us", "n_b0", "n_b1", "bgo_share", "max_mult", "f3", "span_us", "bgo_pha_med",
         "bgo_hi_frac", "ovf_win", "ovf_1ms", "bg_rate", "x5_ratio", "x50_ratio", "saa_dt_s", "abs_mlat",
         "L", "abs_lat", "nb10"]


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def main(ours_csv, feat_dir, tgfs_json, out_csv, trig_csv=None):
    ours = {r["start"]: r for r in csv.DictReader(open(ours_csv))}
    for f in glob.glob(os.path.join(feat_dir, "*.csv")):
        for r in csv.DictReader(open(f)):
            if r["start"] in ours:
                ours[r["start"]].update({k: v for k, v in r.items() if k not in ("fa", "count", "mean")})
    tg = json.load(open(tgfs_json))
    nw = 0
    for t in tg:
        s = t["signal"]["start"]
        if s in ours:
            o = ours[s]
            o["assoc"] = int(t["lightning"]["associated"])
            cp = t["lightning"].get("coincidence_probability")
            o["p_chance"] = "" if cp is None else cp
            o["in_cov"] = int(t["lightning"].get("in_coverage", True))
            o["nb10"] = t["train"]["neighbors_10min"]
            o["is_train"] = int(t["train"]["is_train"])
            nw += 1
    if trig_csv:
        for r in csv.DictReader(open(trig_csv)):
            if r["start"] in ours:
                ours[r["start"]]["trig_tgf"] = r["trig_tgf"]
                ours[r["start"]]["trig_other"] = r["trig_other"]
    rows = list(ours.values())
    for r in rows:
        b0, b1 = fnum(r.get("n_b0")), fnum(r.get("n_b1"))
        r["bgo_share"] = max(b0, b1) / (b0 + b1) if b0 + b1 > 0 else float("nan")
        r["x5_ratio"] = fnum(r.get("x5_obs")) / max(fnum(r.get("x5_exp")), 1e-9)
        r["x50_ratio"] = fnum(r.get("x50_obs")) / max(fnum(r.get("x50_exp")), 1e-9)
        r["abs_mlat"] = abs(fnum(r.get("mlat")))
        r["abs_lat"] = abs(fnum(r.get("lat")))
        fa = fnum(r["fa"])
        incat = str(r.get("in_cat", "")) == "1"
        r["group"] = ("CAT" if incat else "EXTRA") if fa <= 1e-5 else ("NEG" if 1e-3 < fa <= 1 else ("BG" if fa > 1 else "MID"))
    keys = sorted({k for r in rows for k in r})
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"joined {len(rows)} candidates; wwlln rows matched {nw}")
    groups = ["CAT", "EXTRA", "NEG", "BG"]
    for g in groups:
        m = [r for r in rows if r["group"] == g]
        cov = [r for r in m if str(r.get("in_cov", "")) == "1"]
        a = sum(int(r["assoc"]) for r in cov)
        e = sum(fnum(r["p_chance"]) for r in cov if r.get("p_chance") not in ("", None))
        trg = sum(1 for r in m if r.get("trig_tgf"))
        oth = sum(1 for r in m if r.get("trig_other"))
        print(f"{g:6s} n={len(m):6d}  in WWLLN cov {len(cov):6d}  assoc {a:5d} ({100*a/max(len(cov),1):5.2f}%)  "
              f"chance {e:7.2f}  TGF-trig {trg}  other-trig {oth}")
    print()
    print("%-12s" % "feature" + "".join("%28s" % g for g in groups))
    for k in FEATS:
        line = "%-12s" % k
        for g in groups:
            v = np.array([fnum(r.get(k)) for r in rows if r["group"] == g])
            v = v[np.isfinite(v)]
            line += "%28s" % ("%.3g/%.3g/%.3g" % tuple(np.percentile(v, [10, 50, 90])) if len(v) else "-")
        print(line)


if __name__ == "__main__":
    main(*sys.argv[1:])
