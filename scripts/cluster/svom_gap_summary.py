"""Summarise the GTI-internal gap survey (svom_gap_survey.py) over the hours the search actually used.

Hours excluded by the search (`status: excluded`, e.g. unordered_events) are read from a run's
*_hours.json files and separated out: there the 'gaps' come from the time-ordering defect,
not from missing data, and the search never sees them.

Usage: svom_gap_summary.py <gaps.csv> <segs.csv> <run_data_dir> [MU_MIN]
"""
import collections
import csv
import glob
import json
import sys

import numpy as np

gaps, segs, run = sys.argv[1:4]
MU_MIN = float(sys.argv[4]) if len(sys.argv) > 4 else 30.0

excluded = set()
searched_hours = set()
for f in glob.glob(run + "/SVOM_GRM/*/*/*_hours.json"):
    day = f.rsplit("/", 1)[1][:8]
    for h in json.load(open(f))["hours"]:
        tag = "%s_%02d" % (day[2:], h["hour"])
        (excluded if h.get("status") == "excluded" else searched_hours).add(tag)
print("hours: searched %d, excluded %d" % (len(searched_hours), len(excluded)))


def hour_tag(fname):  # svom_grm_evt_YYMMDD_HH_vNN.fits
    p = fname.split("_")
    return p[3] + "_" + p[4]


live = 0.0
for r in csv.DictReader(open(segs)):
    if r["file"] == "file" or r["seg"] == "ERROR":
        continue
    if hour_tag(r["file"]) in searched_hours:
        live += float(r["len"])
rows = [r for r in csv.DictReader(open(gaps)) if r["file"] != "file"]
for r in rows:
    r["L"], r["R"] = float(r["gap_len"]), float(r["rate_keep"])
    r["mu"] = r["L"] * r["R"] if np.isfinite(r["R"]) else np.inf
    r["h"] = hour_tag(r["file"])
for name, sel in (("searched hours", lambda r: r["h"] in searched_hours),
                  ("excluded hours", lambda r: r["h"] in excluded),
                  ("hours not in run", lambda r: r["h"] not in excluded and r["h"] not in searched_hours)):
    G = [r for r in rows if sel(r)]
    D = [r for r in G if r["mu"] >= MU_MIN]
    print("\n== %s: gaps > 10 ms %d, dropouts (mu >= %g) %d" % (name, len(G), MU_MIN, len(D)))
    if not D:
        continue
    L = np.array([r["L"] for r in D])
    mu = np.array([r["mu"] for r in G])
    print("  log10(mu) histogram of all gaps > 10 ms (edges 0..6 by 0.25):",
          np.histogram(np.log10(np.clip(mu, 1e-3, 1e12)), bins=np.arange(0, 6.01, 0.25))[0].tolist())
    print("  dropout length quantiles (ms) 5/25/50/75/95/max:", np.round(np.percentile(L * 1e3, [5, 25, 50, 75, 95, 100]), 1).tolist())
    for lo, hi in ((0.01, 0.02), (0.02, 0.06), (0.06, 0.1), (0.1, 0.5), (0.5, 0.7), (0.7, 10), (10, 1e9)):
        s = (L > lo) & (L <= hi)
        print("    length (%g, %g] s: %d  (sum %.1f s)" % (lo, hi, s.sum(), L[s].sum()))
    kinds = collections.Counter(r["kind"] for r in D)
    empty = sum(int(r["n_all_inside"]) == 0 for r in D)
    print("  kind:", dict(kinds), " no event of any kind inside: %d (%.0f%%)" % (empty, 100.0 * empty / len(D)))
    per_day = collections.Counter(r["h"][:6] for r in D)
    v = np.array(sorted(per_day.values()))
    print("  days with >=1 dropout: %d; per such day median %g, 90%% %g, max %d (%s)" % (
        len(v), np.median(v), np.percentile(v, 90), v.max(), per_day.most_common(1)[0][0]))
    if name == "searched hours":
        print("  total dropout time %.1f s over %.3g s of GTI live time = %.2e" % (L.sum(), live, L.sum() / live))
        short = L[L <= 0.1].sum()
        print("  of which <= 100 ms: %.1f s; > 10 s holes: %d (sum %.0f s)" % (short, (L > 10).sum(), L[L > 10].sum()))
        for r in sorted(D, key=lambda r: -r["L"])[:8]:
            print("    %s seg %s gap at %.3f len %.3f s rate %.0f/s kind %s" % (r["file"], r["seg"], float(r["gap_start"]), r["L"], r["R"], r["kind"]))
