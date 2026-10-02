"""Completeness and catalogue matching of a GBM search run against the published
second Fermi/GBM TGF catalogue (offline table, 2008-07-11 .. 2016-07-31).

Denominator: catalogue entries on days that actually produced search seconds
(`*_hours.json` with `searched_seconds > 0`); entries on days we never searched are
not counted as missed.

Matching: catalogue MET vs our best-bin centre `start+delay+bin/2`, |dt| <= 10 ms.
MET from ISO keeps every fractional digit and counts leap seconds by date.

Writes
  <out>_cat.csv   one row per catalogue entry in range (found / our fa / ...)
  <out>_ours.csv  one row per candidate of ours (in_cat flag, catalogue id)
and prints completeness by brightness and discovery-bin width, by year.

Usage: python gbm_truth_eval.py <run_data_dir> <catalog_dir> <out_prefix> [from YYYY-MM-DD] [to YYYY-MM-DD]
"""
import csv
import glob
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

LEAPS = ("2006-01-01", "2009-01-01", "2012-07-01", "2015-07-01", "2017-01-01")
REF = datetime(2001, 1, 1, tzinfo=timezone.utc)
TOL_S = 0.010
SIG = 1e-5


def met_of(iso):
    b = iso.rstrip("Z")
    h, _, f = b.partition(".")
    t = datetime.strptime(h, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    n = sum(1 for l in LEAPS if t >= datetime.fromisoformat(l).replace(tzinfo=timezone.utc))
    return (t - REF).total_seconds() + (float("0." + f) if f else 0.0) + n


def load_run(run_dir, d0, d1):
    days, ours = {}, []
    for f in sorted(glob.glob(os.path.join(run_dir, "Fermi_GBM", "*", "*", "*_hours.json"))):
        h = json.load(open(f))
        if not (d0 <= h["date"] <= d1):
            continue
        days[h["date"]] = h.get("searched_seconds", 0.0)
        sf = f.replace("_hours.json", "_signals.json")
        if not os.path.exists(sf):
            continue
        for s in json.load(open(sf)):
            m0 = met_of(s["start"])
            ours.append({"start": s["start"], "date": h["date"],
                         "peak": m0 + s["delay"] + s["bin_size_best"] / 2,
                         "fa": s["false_positive_per_year"], "count": s["count"], "mean": s["mean"],
                         "bin_us": s["bin_size_best"] * 1e6,
                         "lat": s["position"]["latitude"], "lon": s["position"]["longitude"]})
    ours.sort(key=lambda o: o["peak"])
    return days, ours


def load_catalog(cat_dir, d0, d1):
    cat = []
    for r in csv.reader(open(os.path.join(cat_dir, "gbm_tgf_catalog_offline.csv"))):
        if not r or r[0].startswith("#"):
            continue
        date = r[6].strip()
        if not (d0 <= date <= d1):
            continue
        cat.append({"id": r[0].strip(), "met": float(r[1]), "b0": float(r[3]), "b1": float(r[4]),
                    "nai": float(r[5]), "date": date, "width_ms": float(r[8]),
                    "lon": float(r[10]), "lat": float(r[11]), "trig": r[14].strip()})
    ww = {r[0].strip() for r in csv.reader(open(os.path.join(cat_dir, "gbm_tgf_catalog_wwlln.csv")))
          if r and not r[0].startswith("#")}
    for c in cat:
        c["wwlln"] = int(c["id"] in ww)
        c["triggered"] = int(c["trig"] not in ("", "NULL"))
    return cat


def main(run_dir, cat_dir, out, d0="2008-01-01", d1="2016-07-31"):
    days, ours = load_run(run_dir, d0, d1)
    cat = load_catalog(cat_dir, d0, d1)
    searched = {d for d, s in days.items() if s > 0}
    om = np.array([o["peak"] for o in ours])
    for o in ours:
        o["cat_id"] = ""
    rows = []
    for c in cat:
        i = np.searchsorted(om, c["met"])
        best = None
        for j in range(max(i - 3, 0), min(i + 3, len(om))):
            if abs(om[j] - c["met"]) <= TOL_S and (best is None or ours[j]["fa"] < ours[best]["fa"]):
                best = j
        if best is not None:
            ours[best]["cat_id"] = c["id"]
        rows.append({**{k: c[k] for k in ("id", "met", "date", "b0", "b1", "nai", "width_ms", "lat", "lon",
                                          "wwlln", "triggered")},
                     "reachable": int(c["date"] in searched), "found": int(best is not None),
                     "our_fa": ours[best]["fa"] if best is not None else "",
                     "our_count": ours[best]["count"] if best is not None else "",
                     "our_bin_us": ours[best]["bin_us"] if best is not None else "",
                     "dt_ms": (om[best] - c["met"]) * 1e3 if best is not None else ""})
    # mark candidates within TOL of any catalogue entry (not only the best one)
    cm = np.array(sorted(c["met"] for c in cat))
    for o in ours:
        i = np.searchsorted(cm, o["peak"])
        o["in_cat"] = int(any(0 <= j < len(cm) and abs(cm[j] - o["peak"]) <= TOL_S for j in (i - 1, i)))
    with open(out + "_cat.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out + "_ours.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ours[0].keys()))
        w.writeheader()
        w.writerows(ours)

    reach = np.array([r["reachable"] for r in rows], bool)
    found = np.array([r["found"] for r in rows], bool)
    fa = np.array([r["our_fa"] if r["our_fa"] != "" else np.inf for r in rows], float)
    sig = fa <= SIG
    tot = np.array([r["b0"] + r["b1"] + r["nai"] for r in rows])
    bgo = np.array([r["b0"] + r["b1"] for r in rows])
    wid = np.array([r["width_ms"] for r in rows])
    yr = np.array([r["date"][:4] for r in rows])
    live = sum(days.values())
    n_sig = sum(1 for o in ours if o["fa"] <= SIG)
    n_sig_cat = sum(1 for o in ours if o["fa"] <= SIG and o["in_cat"])
    print(f"run {run_dir}  {d0}..{d1}")
    print(f"  days listed {len(days)}  searched {len(searched)}  live {live:.4e} s = {live/86400:.1f} d")
    print(f"  candidates {len(ours)}  significant {n_sig}  (in catalogue {n_sig_cat}, not {n_sig - n_sig_cat})")
    print(f"  catalogue in range {len(cat)}, on searched days {reach.sum()}")
    print(f"  ALL: found {found[reach].sum()} ({100*found[reach].mean():.1f}%)  significant {sig[reach].sum()} ({100*sig[reach].mean():.1f}%)")

    def table(label, x, edges):
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = reach & (x >= lo) & (x < hi)
            if m.sum():
                print(f"  {label} {lo:>6g}-{hi:<6g} n={m.sum():5d}  found {100*found[m].mean():5.1f}%  sig {100*sig[m].mean():5.1f}%")
    table("cat total counts", tot, [0, 30, 50, 75, 100, 150, 200, 1e9])
    table("cat BGO counts  ", bgo, [0, 10, 15, 20, 30, 50, 1e9])
    table("cat width ms    ", wid, [0, 0.1, 0.2, 0.5, 1.0, 1e9])
    for y in sorted(set(yr)):
        m = reach & (yr == y)
        if m.sum():
            print(f"  year {y} n={m.sum():5d}  found {100*found[m].mean():5.1f}%  sig {100*sig[m].mean():5.1f}%")
    ww = np.array([r["wwlln"] for r in rows], bool)
    tr = np.array([r["triggered"] for r in rows], bool)
    print(f"  WWLLN-associated n={(ww&reach).sum()} found {100*found[ww&reach].mean():.1f}% sig {100*sig[ww&reach].mean():.1f}%")
    print(f"  triggered        n={(tr&reach).sum()} found {100*found[tr&reach].mean():.1f}% sig {100*sig[tr&reach].mean():.1f}%")


if __name__ == "__main__":
    main(*sys.argv[1:])
