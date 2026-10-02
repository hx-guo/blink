"""Compare two SVOM search outputs candidate by candidate (interval overlap matching).

Old side: a pool JSON (list of {signal, lightning, train}) such as tgfs_svom_v8.json, or a
directory of *_signals.json day files.  New side: a directory of day files.  Only the days
present on the new side are compared.  For each old candidate the offline-corrected fa
(fa * (1 + pmf(count; mean) / sf), OPEN-QUESTIONS §35) is shown next to the matched new fa,
so the sf-fix run can be checked against its offline prediction (the offline value is an
upper bound: the best bin is re-chosen under the new p value).

Usage: svom_cmp_runs.py <old.json|old_dir> <new_dir> [threshold]
"""
import glob
import json
import os
import sys

from scipy.stats import poisson


def load(src):
    if os.path.isdir(src):
        out = []
        for f in sorted(glob.glob(os.path.join(src, "**", "*_signals.json"), recursive=True)):
            for s in json.load(open(f)):
                out.append(s.get("signal", s))
        return out
    return [x.get("signal", x) for x in json.load(open(src))]


def ns(t):
    w, _, f = t.rstrip("Z").partition(".")
    return w, int((f + "000000000")[:9]) if f else 0


def key(t):
    import datetime as dt

    w, n = ns(t)
    return int(dt.datetime.strptime(w, "%Y-%m-%dT%H:%M:%S").timestamp()) * 10**9 + n


old = load(sys.argv[1])
new = load(sys.argv[2])
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5
days = {s["start"][:10] for s in new}
# optional: a list of days (YYYY/MM/DD or YYYY-MM-DD) to keep only ("only") or drop ("drop")
if len(sys.argv) > 5:
    listed = {l.strip().replace("/", "-") for l in open(sys.argv[4]) if l.strip()}
    days = days & listed if sys.argv[5] == "only" else days - listed
    new = [s for s in new if s["start"][:10] in days]
old = [s for s in old if s["start"][:10] in days]
for s in old + new:
    s["a"], s["b"] = key(s["start"]), key(s["stop"])
new.sort(key=lambda s: s["a"])
print("days compared:", sorted(days))
print("old candidates %d, new %d" % (len(old), len(new)))
unmatched_old = []
rows = []
used = set()
j0 = 0
for s in sorted(old, key=lambda s: s["a"]):
    while j0 < len(new) and new[j0]["b"] < s["a"]:
        j0 += 1
    m = None
    j = j0
    while j < len(new) and new[j]["a"] <= s["b"]:
        if new[j]["b"] >= s["a"]:
            m = j
            break
        j += 1
    pred = s["false_positive_per_year"] * (1 + poisson.pmf(s["count"], s["mean"]) / s["sf"]) if s["sf"] > 0 else float("inf")
    if m is None:
        unmatched_old.append((s, pred))
    else:
        used.add(m)
        rows.append((s, new[m], pred))
newonly = [new[k] for k in range(len(new)) if k not in used]
print("matched %d, old-only %d, new-only %d" % (len(rows), len(unmatched_old), len(newonly)))
exact = sum(abs(n["false_positive_per_year"] / p - 1) < 1e-9 for _, n, p in rows if p > 0)
below = sum(n["false_positive_per_year"] < p * (1 - 1e-9) for _, n, p in rows)
above = sum(n["false_positive_per_year"] > p * (1 + 1e-9) for _, n, p in rows)
print("matched: new fa == offline prediction %d, below (better bin found) %d, above %d" % (exact, below, above))
print("old-only with old fa <= 20 (should be 0 if the pool is a superset): %d" % sum(s["false_positive_per_year"] <= 20 for s, _ in unmatched_old))
for s, p in unmatched_old[:10]:
    print("   old-only %s fa_old=%.3g pred=%.3g" % (s["start"], s["false_positive_per_year"], p))
o_sig = sum(s["false_positive_per_year"] <= thr for s in old)
n_sig = sum(s["false_positive_per_year"] <= thr for s in new)
p_sig = sum(p <= thr for s, p in [(r[0], r[2]) for r in rows] + unmatched_old)
print("fa <= %g: old %d, offline-predicted %d, new %d" % (thr, o_sig, p_sig, n_sig))
for s, n, p in rows:
    if (s["false_positive_per_year"] <= thr) != (n["false_positive_per_year"] <= thr) or (p <= thr) != (n["false_positive_per_year"] <= thr):
        print("   %s old %.3g pred %.3g new %.3g (count %d->%d, bin %.3g->%.3g ms)" % (
            s["start"], s["false_positive_per_year"], p, n["false_positive_per_year"], s["count"], n["count"],
            s["bin_size_best"] * 1e3, n["bin_size_best"] * 1e3))
