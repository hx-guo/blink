"""Compare two pool CSVs of the same day, hour by hour. usage: cmp_pool.py old.csv.gz new.csv.gz old_hours new_hours"""
import collections, csv, gzip, json, sys
def rd(p):
    d = collections.defaultdict(dict)
    with gzip.open(p, "rt") as f:
        for r in csv.DictReader(f):
            d[int(r["start"][11:13])][(r["start"], r["stop"])] = r
    return d
a, b = rd(sys.argv[1]), rd(sys.argv[2])
ha = {u["hour"]: u for u in json.load(open(sys.argv[3]))["hours"]}
hb = {u["hour"]: u for u in json.load(open(sys.argv[4]))["hours"]}
same = 0
for h in range(24):
    x, y = a.get(h, {}), b.get(h, {})
    ident = sum(1 for k in x if k in y and x[k] == y[k])
    changed = [k for k in x if k in y and x[k] != y[k]]
    if ident == len(x) == len(y) and ha[h]["status"] == hb[h]["status"]:
        same += 1
        continue
    cols = collections.Counter(c for k in changed for c in x[k] if x[k][c] != y[k][c])
    m = hb[h].get("metrics") or {}
    print("hour %02d old %s %d new %s %d identical %d changed %d gone %d added %d cols %s | stub %s cpdstub %s posdrop %s noeph %s %s" % (
        h, ha[h]["status"], len(x), hb[h]["status"], len(y), ident, len(changed),
        sum(k not in y for k in x), sum(k not in x for k in y), dict(cols),
        m.get("n_stub_detectors"), m.get("n_cpd_stub_tables"), m.get("posatt_rows_dropped"), m.get("dropped_no_ephemeris"),
        (hb[h].get("detail") or "")[-90:]))
    if changed[:1]:
        k = changed[0]; print("   ", {c: (x[k][c], y[k][c]) for c in x[k] if x[k][c] != y[k][c]})
print("hours identical: %d/24, total old %d new %d" % (same, sum(map(len, a.values())), sum(map(len, b.values()))))
bad = sum(1 for v in b.values() for r in v.values() if r["n_core"] != r["count"])
print("n_core != count: %d" % bad)
