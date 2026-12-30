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
RERUN = os.environ.get("NO_RERUN") is None   # NO_RERUN=1 gives the old state, for comparison
for p in sorted(glob.glob(R + "run_patch/bundle_*.tar")) + sorted(glob.glob(R + "run_rerun/bundle_*.tar")) * RERUN:
    if "smoke" in p:
        continue
    with tarfile.open(p) as t:
        for m in t.getmembers():
            if m.name.endswith("/hours.txt") and ("gecam-" + sat) in m.name:
                PATCH.setdefault(m.name.split("/")[-2], []).append((p, m.name[:-9], set(t.extractfile(m).read().decode().strip().split(","))))


def patched(day, hours, pool, vec):
    """Replace the listed hours of a day: ledger entries, pool rows and vectors."""
    for b, pre, hh in PATCH.get(day, []):
        hours, pool, vec = replace(day, hours, pool, vec, b, pre, hh)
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


