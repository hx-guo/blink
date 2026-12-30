"""Event minus lightning time for the catalogue events. usage: py.sh evtime.py <tag> ; writes ana/evtime_<tag>.csv
All WWLLN strokes within 800 km of the sub-satellite point and +-1.5 s; dt = event peak - stroke - light travel time (stroke at 15 km).
Duplicate records (< 0.1 ms and < 50 km) are merged."""
import csv, datetime as dt, gzip, math, sqlite3, sys
tag = sys.argv[1]; db = sqlite3.connect("file:/gecamfs/Exchange/GSDC/missions/AEfiles/WWLLN.db?mode=ro", uri=True); RE = 6371.0
db.execute("pragma writable_schema=on")   # the table is STRICT, unknown to SQLite before 3.37; reading works this way
def parse(x): h, _, f = x.rstrip("Z").partition("."); return dt.datetime.strptime(h, "%Y-%m-%dT%H:%M:%S"), float("0." + (f or "0"))
fm = "%Y-%m-%d %H:%M:%S.%f"
with open("ana/evtime_%s.csv" % tag, "w") as o:
    W = csv.writer(o); W.writerow("sat start tgf dt_ms dist_km".split())
    for s in "abc":
        n = 0; R = list(csv.DictReader(gzip.open("ana/%s_%s_catalog.csv.gz" % (tag, s), "rt")))
        for r in R:
            b, f = parse(r["start"]); f += float(r["delay_us"]) * 1e-6 + float(r["bin_us"]) * 5e-7; la, lo, h = float(r["lat"]), float(r["lon"]), float(r["alt_km"]); got = []
            q = db.execute("select time, lat, lon from lightning where time between ? and ? and lat between ? and ?", ((b + dt.timedelta(seconds=f - 1.5)).strftime(fm), (b + dt.timedelta(seconds=f + 1.5)).strftime(fm), la - 7.3, la + 7.3)).fetchall()
            for t, a, l in q:
                c = math.sin(math.radians(la)) * math.sin(math.radians(a)) + math.cos(math.radians(la)) * math.cos(math.radians(a)) * math.cos(math.radians(lo - l)); g = math.acos(max(-1, min(1, c))); 
                if g * RE > 800: continue
                p, u = RE + h, RE + 15.; path = math.sqrt(p * p + u * u - 2 * p * u * math.cos(g)); x = dt.datetime.strptime(t if "." in t else t + ".0", fm)
                got.append(((b - x).total_seconds() + f - path / 299792.458, g * RE, a, l))
            got.sort(); u = []
            for x in got:
                if u and x[0] - u[-1][0] < 1e-4 and abs(x[2] - u[-1][2]) < .5 and abs(x[3] - u[-1][3]) < .5: continue
                u.append(x)
            n += bool(u); W.writerows([s, r["start"], r["tgf"], "%.4f" % (x[0] * 1e3), "%.0f" % x[1]] for x in u)
            if not u: W.writerow([s, r["start"], r["tgf"], "", ""])
        print(tag, s, "events", len(R), "with a stroke in +-1.5 s", n, flush=True)
