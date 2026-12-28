"""One table of the whole Fermi/GBM pool (fa <= 20, one row per candidate, nothing removed, only marked).

Sources, all searched with the two BGOs only: gbm2016/data to 2016-07-31, team2610/gbm/data to 2017-09-03,
team2610/gbm/bgoonly/data from 2017-09-04.  Vet results come from tars of `blink vet`, WWLLN association from
gbm2016/tgfs.json and ww_ext.csv.  Stops when a count is not the expected one.

Columns: start (string of the signals file), fa (per year, P(X >= k)), count, dur_s (bin_size_best), mean (expected
in that window), lat, lon, assoc, coinc, cover, train, z, burst, pair, gap (0/1, empty = not computed or undecided),
then vetted, delay_s, peak (UTC), altitude_m, stop, neighbors_10min, det_share_max, source.
burst: the GRB test, or within 1 s of a candidate that it flags.

Usage: gbm_pool.py <out.csv> <n_days> <n_rows> <vet.tgz> [<vet.tgz> ...]     prints days, live time and tallies
"""
import collections
import csv
import datetime as dt
import glob
import json
import os
import sys
import tarfile

S = "/scratchfs2/gecam/guohx/"
SOURCES = [("gbm2016", S + "gbm2016/data", "2012", "20160731"),
           ("team2610", S + "team2610/gbm/data", "20160801", "20170903"),
           ("bgoonly", S + "team2610/gbm/bgoonly/data", "20170904", "2021")]
SPLIT = "20160801"
flag = lambda x: "" if x is None else int(x)


def nanos(s):
    t, _, f = s.rstrip("Z").partition(".")
    return int(dt.datetime.fromisoformat(t + "+00:00").timestamp()) * 10**9 + int((f + "0" * 9)[:9])


def utc(n):
    return dt.datetime.fromtimestamp(n // 10**9, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + "%09dZ" % (n % 10**9)


def main(out, n_days, n_rows, *tars):
    vet = {}
    for t in tars:
        with tarfile.open(t) as f:
            for m in f:
                if m.name.endswith("_vet.json"):
                    for v in json.load(f.extractfile(m)):
                        vet[v["start"]] = (v["grb"].get("z"), v["grb"]["flagged"], v["checks"]["overflow_pair"]["flagged"],
                                           v["checks"]["data_gap"]["flagged"], v["det_share_max"])
    ww = {}
    for r in json.load(open(S + "gbm2016/tgfs.json")):
        l, t = r["lightning"], r["train"]
        ww[r["signal"]["start"]] = (int(l["associated"]), l.get("coincidence_probability"), int(l.get("in_coverage", True)),
                                    int(t["is_train"]), t["neighbors_10min"])
    for r in csv.DictReader(open(S + "round2612/gbm/ww_ext.csv")):
        ww[r["start"]] = (int(r["assoc"]), r["cprob"], int(r["cov"]), int(r["is_train"]), r["nb10"])
    rows, days, live = [], collections.Counter(), collections.Counter()
    for name, root, lo, hi in SOURCES:
        for p in sorted(glob.glob(root + "/Fermi_GBM/*/*/*_signals.json")):
            d = os.path.basename(p)[:8]
            if not lo <= d <= hi:
                continue
            days[d] += 1
            live[d >= SPLIT] += json.load(open(p.replace("_signals", "_hours")))["searched_seconds"]
            for s in json.load(open(p)):
                if s["false_positive_per_year"] <= 20:
                    rows.append((s, name))
    assert set(days.values()) == {1} and len(days) == int(n_days), (len(days), n_days)
    assert len(rows) == int(n_rows) == len({s["start"] for s, _ in rows}), (len(rows), n_rows)
    lost = [s["start"] for s, _ in rows if s["start"] not in ww]
    assert not lost, ("no WWLLN row", len(lost), lost[:3])
    bursts = sorted(nanos(s) for s, v in vet.items() if v[1])
    tally = collections.Counter()
    with open(out + ".tmp", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("start,fa,count,dur_s,mean,lat,lon,assoc,coinc,cover,train,z,burst,pair,gap,"
                   "vetted,delay_s,peak,altitude_m,stop,neighbors_10min,det_share_max,source".split(","))
        for s, name in rows:
            t, p, a, v = s["start"], s["position"], ww[s["start"]], vet.get(s["start"])
            z, _, pair, gap, share = v or (None,) * 5
            near = any(abs(nanos(t) - b) <= 10**9 for b in bursts)
            burst = int(near) if v else ""
            peak = nanos(t) + round(s["delay"] * 1e9) + round(s["bin_size_best"] / 2 * 1e9)
            w.writerow([t, s["false_positive_per_year"], s["count"], s["bin_size_best"], s["mean"], p["latitude"],
                        p["longitude"], a[0], "" if a[1] is None else a[1], a[2], a[3], "" if z is None else z, burst,
                        flag(pair), flag(gap), int(v is not None), s["delay"], utc(peak), p["altitude"], s["stop"], a[4],
                        "" if share is None else share, name])
            e = "all" if s["false_positive_per_year"] > 1e-3 else "fa<=1e-3"
            for k, on in (("rows", 1), ("vetted", v), ("no z", v and z is None), ("assoc", a[0]), ("cover", a[2]), ("train", a[3]),
                          ("burst", burst), ("pair", pair), ("gap", gap), ("pair undecided", v and pair is None),
                          ("kept with z", v and z is not None and not (a[3] or burst or pair or gap))):
                for q in {"all", e}:
                    tally[q, k] += bool(on)
    os.replace(out + ".tmp", out)
    for (q, k), n in sorted(tally.items()):
        print(q, k, n)
    print("days", len(days), "with candidates", len({s["start"][:10] for s, _ in rows}))
    for late in (False, True):
        print("from" if late else "before", "2016-08-01: days", sum((d >= SPLIT) == late for d in days),
              "live years %.4f" % (live[late] / 31557600), "seconds %.0f" % live[late])
    k = [s["start"][:10].replace("-", "") for s, _ in rows if "2018" <= s["start"][:4] <= "2020"]
    print("2018..2020: days searched", sum("2018" <= d < "2021" for d in days), "candidates", len(k), "days with candidates", len(set(k)))
    print("sources", dict(collections.Counter(n for _, n in rows)))
    print("days with fewer than 24 searched hours or not listed are in the hours files; first, last day", min(days), max(days))


if __name__ == "__main__":
    main(*sys.argv[1:])
