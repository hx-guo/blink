"""Build per-satellite day task lists from the GRD inventory (size + path per file).

For each day: number of distinct hours (max version per hour) and the largest
hour file (GB) -> memory class. Writes tasks_<sat>_<class>.txt ("gecam-x YYYY-MM-DD").
Peak RSS ~ 2.0 x largest hour file (OPEN-QUESTIONS section 8, B and A measured).
"""
import collections
import os
import re
import sys

INV = sys.argv[1]
OUT = sys.argv[2]
pat = re.compile(r"g([abc])g_evt_(\d{6})_(\d{2})(\d{4})?_v(\d+)\.fits$")
for sat in "abc":
    best = {}
    for line in open(os.path.join(INV, "grd_%s.txt" % sat)):
        size, path = line.split(None, 1)
        m = pat.search(path.strip())
        if not m:
            continue
        day, hh, ver = m.group(2), m.group(3), int(m.group(5))
        k = (day, hh)
        if k not in best or ver > best[k][0]:
            best[k] = (ver, int(size))
    days = collections.defaultdict(list)
    for (day, hh), (ver, size) in best.items():
        days[day].append(size)
    classes = collections.defaultdict(list)
    for day, sizes in sorted(days.items()):
        mx = max(sizes) / 1e9
        mem = 2.2 * mx
        cls = "s" if mem < 5 else ("m" if mem < 11 else "l")
        iso = "20%s-%s-%s" % (day[:2], day[2:4], day[4:6])
        classes[cls].append((iso, len(sizes), mx))
    for cls, rows in classes.items():
        with open(os.path.join(OUT, "tasks_%s_%s.txt" % (sat, cls)), "w") as f:
            for iso, n, mx in rows:
                f.write("gecam-%s %s\n" % (sat, iso))
        print(sat, cls, "days", len(rows), "hours", sum(r[1] for r in rows), "max GB %.2f" % max(r[2] for r in rows))
