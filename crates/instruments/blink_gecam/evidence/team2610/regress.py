"""Field-by-field regression of two signals.json files of the same day.

usage: regress.py <old.json> <new.json>
Reports: candidate counts, how many old candidates have an identical twin in new
(all fields except `features`), and for new: n_core == count reconciliation.
"""
import json
import sys
from collections import Counter

old = json.load(open(sys.argv[1]))
new = json.load(open(sys.argv[2]))
print("old %d new %d" % (len(old), len(new)))


def key(s):
    d = {k: v for k, v in s.items() if k != "features"}
    return json.dumps(d, sort_keys=True)


ko = Counter(key(s) for s in old)
kn = Counter(key(s) for s in new)
common = sum((ko & kn).values())
print("identical except features: %d  only-old %d  only-new %d" % (common, sum((ko - kn).values()), sum((kn - ko).values())))
starts_o = Counter(s["start"] for s in old)
starts_n = Counter(s["start"] for s in new)
print("start-time matches: %d  only-old %d  only-new %d" % (sum((starts_o & starts_n).values()), sum((starts_o - starts_n).values()), sum((starts_n - starts_o).values())))

feat = [s for s in new if s.get("features")]
if feat:
    eq = sum(1 for s in feat if s["features"]["n_core"] == s["count"])
    diff = Counter(int(s["features"]["n_core"] - s["count"]) for s in feat)
    print("features present %d; n_core==count %d (%.4f%%); n_core-count histogram %s" % (len(feat), eq, 100 * eq / len(feat), sorted(diff.items())[:15]))
    has_cpd = sum(1 for s in feat if "cpd_core" in s["features"])
    print("with cpd fields %d" % has_cpd)
