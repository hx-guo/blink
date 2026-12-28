import sys, csv, json, numpy as np, gzip
sys.path.insert(0, "/scratchfs2/gecam/guohx/round2612/gecam")
from gev import *
V="/scratchfs2/gecam/guohx/team2610/gecam/run_v4/gecam-b/"
cat = list(csv.DictReader(open("/scratchfs2/gecam/guohx/team2610/gecam/gecam_tgf_catalog.csv")))
narrow = ['2021-04-25T22:31:42.346340','2021-06-21T22:38:57.377719','2021-07-21T19:38:54.539192','2021-07-21T20:47:36.299346','2021-07-21T20:47:40.807661','2021-08-01T04:38:29.069441','2021-08-09T05:40:44.260704','2021-09-15T16:47:50.907198','2021-10-05T10:16:04.302001','2021-10-21T15:36:52.734478','2021-12-13T23:34:18.149995','2022-06-15T18:06:04.110702']
for ut in narrow:
    d = ut[:10].replace("-", "")
    h = json.load(open(V + "%s/%s_hours.json" % (d[:4], d)))["hours"][int(ut[11:13])]
    u, f = split(ut); sod = u.hour*3600+u.minute*60+u.second+f
    c = []
    with gzip.open(V + "%s/%s_pool.csv.gz" % (d[:4], d), "rt") as fh:
        for r in csv.DictReader(fh):
            if r["start"][11:16] == ut[11:16]:
                s, g = split(r["start"]); x = s.hour*3600+s.minute*60+s.second+g+float(r["delay_us"])*1e-6 - sod
                if -1e-3 <= x <= 3e-3: c.append((float(r["fa"]), float(r["bin_us"]), int(r["count"]), round(x*1e6)))
    k = [r for r in cat if r["UT"] == ut][0]
    ev = window("b", ut, -0.003, 0.005)
    s = "no GRD events in +-ms"
    if ev is not None and len(ev["t"]):
        t = ev["t"]; hi = np.searchsorted(t, t + 2e-4); n = hi - np.arange(len(t)); i = n.argmax()
        s = "dens200us %d bg %.1f" % (n[i], len(t) / 0.008 * 2e-4)
    print(ut, "NC %.0f dur %.0f" % (float(k["NetCounts"]), float(k["Duration_us"])), h["status"], (h.get("detail") or "")[-60:], "ndet", (h.get("metrics") or {}).get("n_detectors"), "cands", sorted(c)[:3], s)
# catalogue-wide board synchrony: share of the events in the densest 200 us that sit in a <=150 ns group of >=3 detectors on ONE board
print("--- board synchrony over the catalogue")
rows = []
for k in cat:
    ev = window("b", k["UT"], -0.003, 0.005)
    if ev is None or not len(ev["t"]):
        rows.append((None, k["UT"])); continue
    t = ev["t"]; hi = np.searchsorted(t, t + 2e-4); n = hi - np.arange(len(t)); i = n.argmax(); s = slice(i, hi[i])
    tt, b = t[s], boards("b", ev["det"][s]); m = 0
    for g in range(5):
        x = np.sort(tt[b == g])
        if len(x):
            for q in np.split(x, np.flatnonzero(np.diff(x) > 1.5e-7) + 1):
                if len(q) >= 3: m += len(q)
    rows.append((m / len(tt), k["UT"], len(tt), float(k["NetCounts"])))
v = sorted([r for r in rows if r[0] is not None], reverse=True)
print("n", len(v), "no events", [r[1] for r in rows if r[0] is None])
for r in v[:8]: print("  %.2f %s n=%d NC=%.0f" % r)
