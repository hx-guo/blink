"""Old against new candidates in the hours searched again (run_rerun/). usage: py.sh cmp_rerun.py <out.csv>
Old = the day as merged so far (run_v4 or run_w1, with run_patch). Per hour: identical rows (start, stop, count), changed (windows overlap),
vanished, new; vanished rows are split into inside a removed second, within 1 s of one, and elsewhere, with their false-alarm rate.
Catalogue events (s1, p1) of these hours are looked up one by one."""
import bisect, collections, csv, glob, gzip, io, json, os, sys, tarfile
T = "/scratchfs2/gecam/guohx/team2610/gecam/run_v4/"; EP = {"a": 2019, "b": 2019, "c": 2021}
import datetime as dt
def sec(iso, s): h, _, f = iso.rstrip("Z").partition("."); return (dt.datetime.strptime(h, "%Y-%m-%dT%H:%M:%S") - dt.datetime(EP[s], 1, 1)).total_seconds() + float("0." + (f or "0"))
bad = {}
for p in glob.glob("ana/pile2_hits_?.jsonl"):
    for l in open(p): j = json.loads(l); bad[(j["inst"], j["day"].replace("-", ""), j["hour"])] = {int(k) for k in j["sec"]}
W1, PA, RR = {}, {}, {}
for p in glob.glob("run_w1/*/*.tar"):
    i = p.split("/")[1]
    with tarfile.open(p) as t:
        for m in t.getnames():
            if m.endswith("_pool.csv.gz"): W1[(i, m.split("/")[-1][:8])] = (p, m)
for D, X in ((PA, "run_patch"), (RR, "run_rerun")):
    for p in sorted(glob.glob(X + "/bundle_*.tar")):
        if "smoke" in p: continue
        with tarfile.open(p) as t:
            for m in t.getnames():
                if m.endswith("/hours.txt"): q = m.split("/"); D.setdefault((q[-3], q[-2]), []).append((p, m[:-9], t.extractfile(m).read().decode().strip().split(",")))
def rows(p, m):
    if m is None: return csv.DictReader(gzip.open(p, "rt"))
    with tarfile.open(p) as t: return csv.DictReader(io.StringIO(gzip.decompress(t.extractfile(m).read()).decode()))
cat = collections.defaultdict(list)
for tag in ("s1", "p1"):
    for s in "abc":
        f = "ana/%s_%s_catalog.csv.gz" % (tag, s)
        if os.path.exists(f):
            for r in csv.DictReader(gzip.open(f, "rt")): cat[("gecam-" + s, r["start"][:10].replace("-", ""), r["start"][11:13])].append((tag, r))
tot = collections.defaultdict(collections.Counter); out = csv.writer(open(sys.argv[1], "w")); out.writerow("inst day hour old new identical changed vanished_in_removed vanished_near vanished_else vanished_else_fa1e-3 new_only new_only_fa1e-3 catalogue catalogue_missing".split()); far = []; ce = []; els = csv.writer(open(sys.argv[1].replace(".csv", "_else.csv"), "w")); els.writerow("inst day hour start stop bin_us fa alt_km".split())
for (i, d), L in sorted(RR.items()):
    s = i[-1]; src = W1.get((i, d)); v4 = glob.glob(T + "%s/*/%s_pool.csv.gz" % (i, d)); hh = {h for x in L for h in x[2]}
    if not src and not v4: tot[i]["day not searched before"] += 1; continue
    old = collections.defaultdict(list); new = collections.defaultdict(list)
    for r in rows(*src) if src else rows(v4[0], None):
        if r["start"][11:13] in hh: old[r["start"][11:13]].append(r)
    for p, pre, H in PA.get((i, d), []):
        if set(H) & hh:
            for h in set(H) & hh: old[h] = []
            for r in rows(p, pre + d + "_pool.csv.gz"):
                if r["start"][11:13] in set(H) & hh: old[r["start"][11:13]].append(r)
    for p, pre, H in L:
        for r in rows(p, pre + d + "_pool.csv.gz"):
            if r["start"][11:13] in H: new[r["start"][11:13]].append(r)
    for h in sorted(hh):
        B = bad.get((i, d, h), set()); c = collections.Counter(old=len(old[h]), new=len(new[h])); K = lambda r: (r["start"], r["stop"], r["count"])
        no = {K(r) for r in old[h]}; nn = {K(r) for r in new[h]}; c["identical"] = len(no & nn); O = [r for r in old[h] if K(r) not in nn]; N = [r for r in new[h] if K(r) not in no]
        def hits(R, S):   # rows of R whose window overlaps a window of S
            iv = sorted((r["start"], r["stop"]) for r in S); st = [x[0] for x in iv]; w = [r for r in R]; g = set()
            for k, r in enumerate(w):
                j = bisect.bisect_right(st, r["stop"])
                if any(iv[q][1] >= r["start"] for q in range(max(0, j - 30), j)): g.add(k)
            return g
        a, b = hits(O, new[h]), hits(N, old[h]); c["changed"] = len(a)
        for k, r in enumerate(O):
            if k in a: continue
            x, y = int(sec(r["start"], s)), int(sec(r["stop"], s)); fa = float(r["fa"])
            if B & set(range(x, y + 1)): c["vanished_in_removed"] += 1
            elif B & set(range(x - 1, y + 2)): c["vanished_near"] += 1
            else:
                c["vanished_else"] += 1; els.writerow([i, d, h, r["start"], r["stop"], r["bin_us"], r["fa"], r["alt_km"]]); c["vanished_else_fa1e-3"] += fa <= 1e-3
                if fa <= 1e-3: far.append((i, r["start"], r["count"], r["fa"]))
        for k, r in enumerate(N):
            if k not in b: c["new_only"] += 1; c["new_only_fa1e-3"] += float(r["fa"]) <= 1e-3
        for tag, r in cat.get((i, d, h), []):
            c["catalogue"] += 1; q = [n for n in new[h] if n["start"] <= r["stop"] and n["stop"] >= r["start"]]; c["catalogue_missing"] += not q
            same = any(K(n) == K(r) for n in q); ce.append((tag, i, r["start"], "MISSING" if not q else "identical" if same else "changed %s -> %s" % (r["count"], q[0]["count"])))
        out.writerow([i, d, h] + [c[k] for k in "old new identical changed vanished_in_removed vanished_near vanished_else vanished_else_fa1e-3 new_only new_only_fa1e-3 catalogue catalogue_missing".split()]); c["hours"] = 1; c["hours without old candidates"] = not old[h]; tot[i] += c
for i in sorted(tot): print(i, dict(tot[i]))
print("vanished away from removed seconds, fa <= 1e-3:", len(far), far[:20]); print("catalogue events in these hours:", len(ce)); print(*ce, sep="\n")
