"""03B 重跑与 v19 逐条对账：python3 reconcile_full.py <解包目录> <v19 tgfs_grid03b.json> <grid_mask_v19.csv>

解包目录下是各 worker 的 data/（tar 全部解到同一处）。起点按 461.1 µs 时钟修正对齐，容差 3 ms。
"""
import bisect, collections, csv, datetime as D, glob, json, sys

root, v19, mask = sys.argv[1:4]
E0 = D.datetime(2018, 1, 1)
sec = lambda t: (D.datetime.strptime(t.rstrip("Z")[:26], "%Y-%m-%dT%H:%M:%S.%f") - E0).total_seconds()
files = glob.glob(f"{root}/**/*_signals.json", recursive=True)
days = {f.split("/")[-1][:8] for f in files}
new = [s for f in files for s in json.load(open(f))]
live, metrics = 0.0, collections.Counter()
for f in files:
    h = json.load(open(f.replace("_signals", "_hours")))
    live += h["searched_seconds"] / 3600
    for x in h["hours"]:
        metrics.update(x.get("metrics") or {})
cls = {r["start"][:23]: r["class_m2"] for r in csv.DictReader(open(mask)) if r["sat"] == "GRID-03B"}
old = [x for x in json.load(open(v19)) if x["signal"]["start"][:10].replace("-", "") in days]
print("days", len(days), "live h %.1f" % live, "candidates", len(new), "v19", len(old))
print({k: round(v, 1) for k, v in metrics.items()})
tn = sorted(sec(s["start"]) for s in new)
to = sorted(sec(x["signal"]["start"]) + 461.1e-6 for x in old)
def near(t, a):
    i = bisect.bisect_left(a, t - 0.003)
    return i < len(a) and a[i] <= t + 0.003
lost, kept = collections.Counter(), collections.Counter()
for x in old:
    s = x["signal"]; c = cls.get(s["start"][:23], "fa>1e-5")
    late = "no-pos" if s["start"] >= "2024-02-09" else "pos"
    if near(sec(s["start"]) + 461.1e-6, tn):
        kept[c, late] += 1
    else:
        lost[c, late] += 1
        if c in ("A", "B", "mid") or x["lightning"]["associated"]:
            print("lost", s["start"], c, late, "%.1e" % s["false_positive_per_year"], x["lightning"]["associated"])
print("kept", dict(kept)); print("lost", dict(lost))
extra = [s for s in new if not near(sec(s["start"]), to)]
print("new only", len(extra), "significant", [(s["start"], "%.1e" % s["false_positive_per_year"]) for s in extra if s["false_positive_per_year"] <= 1e-5])
