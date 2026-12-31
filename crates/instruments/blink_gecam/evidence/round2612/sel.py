"""GECAM selection chain over whole runs (OPEN-QUESTIONS 42), one shard.

usage: sel.py <a|b|c> <out_prefix> <worker> <workers> [days_file]
Day sources: run_w1/<inst>/<day>.tar (preferred) or run_v4/<inst>/<year>/<day>_*.
Only rows with best bin >= 10 us are tested (OPEN-QUESTIONS 30); the rest are counted in the ledger.

out: <prefix>_rows.csv.gz   every tested row with fa_m <= KEEP or matched to a published TGF, with
                            p_cpd, p_soft, p_det, nb10, det window vectors and live detector counts
     <prefix>_ledger.csv    per day: searched seconds, rows, rows >= 10 us, bad-position rows
     <prefix>_hist.csv      histogram of log10 fa_m (0.25 dex) for all tested rows, per year
"""
import csv, datetime as dt, glob, gzip, io, itertools, json, math, os, sys, tarfile
import numpy as np
from scipy.special import gammaln
from scipy.stats import binom, poisson

T = "/scratchfs2/gecam/guohx/team2610/gecam/"
R = "/scratchfs2/gecam/guohx/round2612/gecam/"
YR = 365.25 * 86400
KEEP = 10.0
sat, out, w, ws = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
want = {l.strip().replace("-", "") for l in open(sys.argv[5])} if len(sys.argv) > 5 else None
NCPD, NGRD = {"a": (8, 25), "b": (8, 25), "c": (2, 12)}[sat]
FULL_RATIO = 0.10 / (8 / 25)  # CPD/GRD of published TGFs (p99), per CPD/GRD detector-count ratio
SHARE = 0.136 * 25            # brightest-detector share of published TGFs (max), times the number of GRDs


def unix(iso):
    h, _, f = iso.rstrip("Z").partition(".")
    return dt.datetime.strptime(h, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp() + (float("0." + f) if f else 0.0)


def days():
    d = {}
    for p in glob.glob(T + "run_v4/gecam-%s/*/*_hours.json" % sat):
        d[os.path.basename(p)[:8]] = p[:-11]
    for p in glob.glob(R + "run_w1/gecam-%s/*.tar" % sat):
        if os.path.basename(p).startswith("bundle"):
            with tarfile.open(p) as t:
                d.update({m.split("/")[0]: p for m in t.getnames() if m.endswith("_hours.json")})
        else:
            d[os.path.basename(p)[:8]] = p
    return sorted((k, v) for k, v in d.items() if want is None or k in want)


def load(src, day):
    if src.endswith(".tar"):
        t = tarfile.open(src)
        get = lambda s: next((t.extractfile(m).read() for m in t.getmembers() if m.name.endswith(day + s)), None)
    else:
        get = lambda s: open(src + s, "rb").read()
    return (json.loads(get("_hours.json")), io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(get("_pool.csv.gz")))),
            io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(get("_vec.jsonl.gz")))))


# day -> [(bundle, prefix, hours)], applied in order: run_patch (version rule and stub fix), then run_rerun (hours with lost event times)
PATCH = {}
W9 = {}      # day -> hours searched with blink_w9, which also cuts the seconds with lost event times
LIST = os.environ.get("LIST")     # only write the candidates exactlive.py has to look at (log10 fa_m <= -2, any position)
NOSIDE = set()                    # candidates whose background exactside.py could not judge
EXACT = {}                        # candidate -> recorded / exact background live time, from exactlive.py (EXACT=file)
COL = ["start", "stop", "t0_us", "bin_us", "bg_live_s", "w9"]
if os.environ.get("EXACT"):
    for r in csv.DictReader(open(os.environ["EXACT"])):
        if r["inst"] == "gecam-" + sat:
            EXACT[tuple(r[c] for c in COL)] = float(r["factor"])
            if r.get("no_side") == "1":
                NOSIDE.add(tuple(r[c] for c in COL))
RERUN = os.environ.get("NO_RERUN") is None   # NO_RERUN=1 gives the old state, for comparison
EXTRA = os.environ.get("EXTRA_PATCH", "")   # run_check: the random sample, only for check_cmp.sh
SNAP = R + os.environ["SNAP"] + "/" if os.environ.get("SNAP") else R   # snapshot (hard links) of the bundles: running jobs replace theirs by longer ones
for p in sorted(glob.glob(SNAP + "run_patch/bundle_*.tar")) + sorted(glob.glob(SNAP + "run_rerun/bundle_*.tar")) * RERUN + sorted(glob.glob(R + EXTRA + "/bundle_*.tar")) * bool(EXTRA):
    if "smoke" in p or (os.environ.get("BUNDLES") and os.path.relpath(p, SNAP) not in open(os.environ["BUNDLES"]).read().split()):   # BUNDLES: a fixed list, so that several runs see the same state
        continue
    with tarfile.open(p) as t:
        for m in t.getmembers():
            if m.name.endswith("/hours.txt") and ("gecam-" + sat) in m.name:
                PATCH.setdefault(m.name.split("/")[-2], []).append((p, m.name[:-9], set(t.extractfile(m).read().decode().strip().split(","))))


def patched(day, hours, pool, vec):
    """Replace the listed hours of a day: ledger entries, pool rows and vectors."""
    for b, pre, hh in PATCH.get(day, []):
        hours, pool, vec = replace(day, hours, pool, vec, b, pre, hh)
        if "/run_patch/" not in b:
            W9.setdefault(day, set()).update(hh)
    return hours, pool, vec


def replace(day, hours, pool, vec, b, pre, hh):
    with tarfile.open(b) as t:
        raw = {k: t.extractfile(pre + day + k).read() for k in ("_hours.json", "_pool.csv.gz", "_vec.jsonl.gz")}
    new = {u["hour"]: u for u in json.loads(raw["_hours.json"])["hours"] if "%02d" % u["hour"] in hh}
    hours["hours"] = [new.get(u["hour"], u) for u in hours["hours"]]
    hours["searched_seconds"] = sum(u["searched_seconds"] for u in hours["hours"] if u["status"] == "searched")
    np_, nv = gzip.decompress(raw["_pool.csv.gz"]).decode().splitlines(True), gzip.decompress(raw["_vec.jsonl.gz"]).decode().splitlines(True)
    head = next(pool)
    assert head.strip() == np_[0].strip(), day
    P = itertools.chain([head], (l for l in pool if l[11:13] not in hh), (l for l in np_[1:] if l[11:13] in hh))
    V = itertools.chain((l for l in vec if l[l.index('"', 9) + 12:l.index('"', 9) + 14] not in hh), (l for l in nv if l[l.index('"', 9) + 12:l.index('"', 9) + 14] in hh))
    return hours, P, V


def logsf(k, lam):
    """log P(X >= k), Poisson, exact down to the leading-term expansion in the far tail."""
    p = poisson.sf(k - 1, lam)
    with np.errstate(divide="ignore", invalid="ignore"):
        lead = k * np.log(lam) - lam - gammaln(k + 1) - np.log1p(-np.minimum(lam / (k + 1), 0.999999))
        return np.where(k <= 0, 0.0, np.where(p > 1e-290, np.log(np.maximum(p, 1e-300)), lead))


cat = {}
if sat == "b":
    for r in csv.DictReader(open(T + "gecam_tgf_catalog.csv")):
        cat.setdefault(r["UT"][:10].replace("-", ""), []).append(r["UT"])
N = ["bin_us", "delay_us", "count", "mean", "fa", "lon", "lat", "alt_km", "det_max", "n", "n_acd", "n_bg", "n_acd_bg", "n_core", "n_det_hit",
     "f2_n", "f3_n", "hard_core", "bg_n", "bg_hard", "bg_live_s", "n_core_m150", "bg_n_m150", "cpd_core", "cpd_same0", "cpd_near100ns"]
D = ["lam_m", "log10_fa_m", "p_cpd", "p_soft", "p_det", "cpd_env", "nb10", "grd_live", "cpd_live", "log10_fa_m_recorded", "live_factor", "bg_undecided"]
if LIST:
    fl = gzip.open(LIST, "wt"); L = csv.writer(fl); L.writerow(["inst"] + COL + ["factor", "n_core_m150", "bg_n_m150"] * bool(os.environ.get("EXACT"))); n_list = 0
missing = 0; changed = 0
fo = gzip.open(os.devnull if LIST else out + "_rows.csv.gz", "wt"); W = csv.writer(fo); W.writerow(["start", "stop", "tgf"] + N + D + ["window"])
led = open(os.devnull if LIST else out + "_ledger.csv", "w"); led.write("day,src,searched_s,rows,rows10,badpos\n")
edges = np.arange(-300, 12.01, 0.25); hist = {}
for i, (day, src) in enumerate(days()):
    if i % ws != w:
        continue
    hours, pool, vec = patched(day, *load(src, day))
    live = {}
    for u in hours["hours"]:
        m = u.get("metrics") or {}
        if u["status"] == "searched":
            # run_v4 counted loaded detectors, run_w1 counts slots and stubs
            live[u["hour"]] = (m["n_detectors"] - m.get("n_stub_detectors", 0), m["n_cpd_detectors"], u["searched_seconds"])
    r = csv.reader(pool); h = next(r); ix = [h.index(c) for c in N]; ib = h.index("bin_us"); n_all = bad = 0
    st, sp, A = [], [], []
    for x in r:
        n_all += 1
        if float(x[ib]) >= 10.0:
            st.append(x[0]); sp.append(x[1]); A.append([float(x[j]) if x[j] else np.nan for j in ix])
    led_row = [day, ("w1" if src.endswith(".tar") else "v4") + ("p" if day in PATCH else ""), "%.1f" % hours["searched_seconds"], n_all, len(A)]
    if not A:
        led.write(",".join(map(str, led_row + [0])) + "\n"); continue
    A = np.array(A); c = {k: A[:, j] for j, k in enumerate(N)}
    good = (c["alt_km"] > 100) & (c["alt_km"] < 900)
    led.write(",".join(map(str, led_row + [int((~good).sum())])) + "\n")
    W_s = c["bin_us"] * 1e-6
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = c["bg_n_m150"] / c["bg_live_s"] * W_s
        lfa = (logsf(c["n_core_m150"], lam) + np.log(YR / W_s)) / math.log(10)
    ok = np.isfinite(lam) & (lam > 0)
    lfa = np.where(ok, lfa, np.nan); lfa0 = lfa.copy(); fac = np.ones(len(lfa)); nos = np.zeros(len(lfa), int)
    if LIST or os.environ.get("EXACT"):
        look = np.flatnonzero(lfa0 <= -2)
        key = [(st[j], sp[j], repr(float(c["delay_us"][j])), repr(float(c["bin_us"][j])), repr(float(c["bg_live_s"][j])), str(int(st[j][11:13] in W9.get(day, ())))) for j in look]
        if LIST and not os.environ.get("EXACT"):
            L.writerows([("gecam-" + sat,) + k for k in key]); n_list += len(key)
            continue
        missing += sum(k not in EXACT for k in key)
        fac[look] = [EXACT.get(k, 1.0) for k in key]
        nos[look] = [k in NOSIDE for k in key]
        assert (fac >= 1).all(), day
        x = fac > 1; changed += int(x.sum())
        if x.any():
            lam = np.where(x, lam * fac, lam); c["bg_live_s"] = c["bg_live_s"] / fac
            lfa = np.where(x, (logsf(c["n_core_m150"], lam) + np.log(YR / W_s)) / math.log(10), lfa)
            assert (lfa[x] >= lfa0[x] - 1e-9).all() and (lfa[~x & ok] == lfa0[~x & ok]).all(), day
        if LIST:   # second list, for exactside.py: candidates that still count after the first correction (GAP_ONLY=1: only those with a gap)
            y = [(k, j) for k, j in zip(key, look) if (fac[j] > 1 or not os.environ.get("GAP_ONLY")) and lfa[j] <= -2]
            L.writerows([("gecam-" + sat,) + k + (repr(float(fac[j])), int(c["n_core_m150"][j]), int(c["bg_n_m150"][j])) for k, j in y]); n_list += len(y)
            continue
    hist.setdefault(day[:4], np.zeros(len(edges) - 1)); hist[day[:4]] += np.histogram(np.clip(lfa[ok & good], -299.9, 11.9), edges)[0]
    t = np.array([unix(s) for s in st]) + c["delay_us"] * 1e-6
    g = np.array([live[int(s[11:13])][0] for s in st], float); q = np.array([live[int(s[11:13])][1] for s in st], float)
    ref = np.sort(t[lfa <= -2]); nb = np.searchsorted(ref, t + 10) - np.searchsorted(ref, t - 10) - (lfa <= -2)
    tgf = np.full(len(t), "", object)
    for ut in cat.get(day, []):
        u = unix(ut); tgf[(t >= u - 1e-3) & (t <= u + 3e-3)] = ut
    keep = np.flatnonzero((good & (lfa0 <= math.log10(KEEP))) | (tgf != ""))
    vs = {}
    if len(keep):
        kk = {st[j] for j in keep}
        for l in vec:
            s = l[11:l.index('"', 11)]
            if s in kk:
                vs[s] = json.loads(l)["window"]
    for j in keep:
        n, n_win = c["n_core"][j], c["n"][j]
        cp = c["cpd_core"][j]
        p_cpd = poisson.sf(cp - 1, FULL_RATIO * q[j] / g[j] * n) if np.isfinite(cp) and q[j] > 0 else 1.0
        p_soft = binom.cdf(c["hard_core"][j], n, c["bg_hard"][j] / max(c["bg_n"][j], 1))
        v = vs.get(st[j]); tot = sum(v) if v else 0
        p_det = binom.sf(max(v) - 1, tot, min(SHARE / g[j], 1.0)) if tot else 1.0
        env = c["n_acd_bg"][j] / 2.0 / q[j] if q[j] > 0 and np.isfinite(c["n_acd_bg"][j]) else np.nan
        W.writerow([st[j], sp[j], tgf[j]] + ["%.7g" % c[k][j] for k in N] + ["%.6g" % z for z in (lam[j], lfa[j], p_cpd, p_soft, p_det, env, nb[j], g[j], q[j], lfa0[j], fac[j], nos[j])] + [";".join(map(str, v or []))])
fo.close(); led.close()
if LIST:
    fl.close(); print("listed", sat, w, ws, n_list); sys.exit()
if os.environ.get("EXACT") and not LIST:
    print("exact live time: changed", changed, "without a value (recorded value kept)", missing)
with open(out + "_hist.csv", "w") as f:
    f.write("lo," + ",".join(sorted(hist)) + "\n")
    for j in range(len(edges) - 1):
        f.write("%.2f," % edges[j] + ",".join("%d" % hist[y][j] for y in sorted(hist)) + "\n")
print("done", sat, w, ws)
