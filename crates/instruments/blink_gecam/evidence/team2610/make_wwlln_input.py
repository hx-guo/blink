"""Turn a selection CSV (rows with pool columns incl. start/stop) into the
data/<NAME>/YYYY/MM/YYYYMMDD_signals.json layout that `blink wwlln` loads.

usage: make_wwlln_input.py <selection.csv[.gz]> <out_root> <NAME e.g. GECAM-B>
"""
import csv
import gzip
import json
import os
import sys
from collections import defaultdict

src, root, name = sys.argv[1:4]
op = gzip.open if src.endswith(".gz") else open
by_day = defaultdict(list)
with op(src, "rt") as f:
    for r in csv.DictReader(f):
        s = {
            "start": r["start"], "stop": r["stop"],
            "bin_size_min": float(r["bin_min_us"]) * 1e-6, "bin_size_max": float(r["bin_max_us"]) * 1e-6,
            "bin_size_best": float(r["bin_us"]) * 1e-6, "delay": float(r["delay_us"]) * 1e-6,
            "count": int(float(r["count"])), "mean": float(r["mean"]), "sf": float(r["sf"]),
            "false_positive_per_year": float(r["fa"]),
            "position": {"longitude": float(r["lon"]), "latitude": float(r["lat"]),
                         "altitude": float(r["alt_km"]) * 1e3},
            "instrument": name,
        }
        by_day[r["start"][:10]].append(s)
n = 0
for day, rows in by_day.items():
    y, m, d = day.split("-")
    out = os.path.join(root, "data", name, y, m)
    os.makedirs(out, exist_ok=True)
    rows.sort(key=lambda s: s["start"])
    json.dump(rows, open(os.path.join(out, "%s%s%s_signals.json" % (y, m, d)), "w"))
    n += len(rows)
print("wrote %d candidates over %d days" % (n, len(by_day)))
