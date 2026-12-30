"""Why candidates vanish away from removed seconds. usage: py.sh else_why.py <inst> <yyyymmdd> <hh> [...]"""
import csv, glob, gzip, io, json, sys, tarfile, collections
import datetime as dt
A = sys.argv[1:]
def sec(iso, s): h, _, f = iso.rstrip("Z").partition("."); return (dt.datetime.strptime(h, "%Y-%m-%dT%H:%M:%S") - dt.datetime(2021 if s == "c" else 2019, 1, 1)).total_seconds() + float("0." + (f or "0"))
for i, d, h in zip(A[::3], A[1::3], A[2::3]):
    B = set()
    for p in glob.glob("ana/pile2_hits_?.jsonl"):
        for l in open(p):
            j = json.loads(l)
            if (j["inst"], j["day"].replace("-", ""), j["hour"]) == (i, d, h): B = {int(k) for k in j["sec"]}
    def get(p, end, pre=""):
        with tarfile.open(p) as t: m = [m for m in t.getnames() if d in m and i in ("/" + m + i) and m.endswith(end) and (not pre or i in m)]; return t.extractfile(m[0]).read() if m else None
    src = None; v4 = glob.glob("/scratchfs2/gecam/guohx/team2610/gecam/run_v4/%s/*/%s_pool.csv.gz" % (i, d))
    for p in glob.glob("run_w1/%s/*.tar" % i):
        with tarfile.open(p) as t:
            if any(d + "_pool" in m for m in t.getnames()): src = p
    O = gzip.decompress(get(src, d + "_pool.csv.gz")) if src else gzip.open(v4[0]).read(); OH = json.loads(get(src, "_hours.json") if src else open(v4[0].replace("_pool.csv.gz", "_hours.json")).read())
    for p in sorted(glob.glob("run_rerun/bundle_*.tar")):
        x = get(p, d + "_pool.csv.gz", i)
        if x: N = gzip.decompress(x); NH = json.loads(get(p, "_hours.json", i))
    pat = [p for p in glob.glob("run_patch/bundle_*.tar") if "smoke" not in p and get(p, d + "_pool.csv.gz", i)]
    o = [r for r in csv.DictReader(io.StringIO(O.decode())) if r["start"][11:13] == h]; n = [r for r in csv.DictReader(io.StringIO(N.decode())) if r["start"][11:13] == h]
    a, b = ([u for u in H["hours"] if u["hour"] == int(h)][0] for H in (OH, NH)); ma, mb = a.get("metrics") or {}, b.get("metrics") or {}
    print("==", i, d, h, "source", src or "run_v4", "patched in", pat, "| candidates", len(o), len(n), "searched", a["searched_seconds"], b["searched_seconds"], a.get("file"), b.get("file")); print("  metrics that differ", {k: (ma.get(k), mb.get(k)) for k in sorted(set(ma) | set(mb)) if ma.get(k) != mb.get(k)})
    iv = [(r["start"], r["stop"]) for r in n]; V = [r for r in o if not any(x <= r["stop"] and y >= r["start"] for x, y in iv) and not B & set(range(int(sec(r["start"], i[-1])) - 1, int(sec(r["stop"], i[-1])) + 2))]
    print("  removed seconds", len(B), "vanished elsewhere", len(V)); s = i[-1]
    for r in V[:12]:
        t = sec(r["start"], s); q = min(B, key=lambda z: abs(z - t)) if B else 0; print("   ", r["start"], "distance to nearest removed second %.2f" % (t - q), {k: r[k] for k in ("bin_us", "count", "mean", "fa", "n_bg", "det_max")})
    if V: print("   distances", collections.Counter(round(min(abs(z - sec(r["start"], s)) for z in B)) if B else None for r in V)); print("   seconds", collections.Counter(int(sec(r["start"], s)) for r in V).most_common(8))
    C = [(r, m) for r in o for m in n if m["start"] <= r["stop"] and m["stop"] >= r["start"] and (m["start"], m["stop"], m["count"]) != (r["start"], r["stop"], r["count"])][:5]
    for r, m in C: print("   changed", r["start"], r["count"], r["mean"], "->", m["start"], m["count"], m["mean"])
