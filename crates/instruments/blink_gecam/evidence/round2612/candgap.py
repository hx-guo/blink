"""Candidates of run_v4 and of the first days of run_w1 that the chain uses, next to a gap. usage: py.sh candgap.py <gap csv> <out.csv> <processes>
Used by the chain: best bin >= 10 us and log10 fa_m <= -2, the limit of the neighbour count of S5 (sel.py), whatever the position; the GRB rule reads
events, not candidates. Next to a gap: a gap >= 1 s overlaps [start - 1 s, stop + 1 s], the widest background window (n_acd_bg)."""
import csv, glob, gzip, io, math, sys, collections, tarfile
from multiprocessing import Pool
import numpy as np
from pilecand import met
from gev import EPOCH
from scipy.special import gammaln
from scipy.stats import poisson
V4 = "/scratchfs2/gecam/guohx/team2610/gecam/run_v4/"; YR = 365.25 * 86400
W1 = {}
for p in glob.glob("run_w1/*/*.tar"):
    with tarfile.open(p) as t: W1.update({(p.split("/")[1], m.split("/")[-1][:8]): (p, m) for m in t.getnames() if m.endswith("_pool.csv.gz")})
def logsf(k, lam):   # as in sel.py
    p = poisson.sf(k - 1, lam)
    with np.errstate(divide="ignore", invalid="ignore"):
        lead = k * np.log(lam) - lam - gammaln(k + 1) - np.log1p(-np.minimum(lam / (k + 1), 0.999999)); return np.where(k <= 0, 0.0, np.where(p > 1e-290, np.log(np.maximum(p, 1e-300)), lead))
def day(a):
    inst, d, H = a; s = inst[-1]; X = []; p = glob.glob(V4 + "%s/*/%s_pool.csv.gz" % (inst, d.replace("-", "")))
    if (inst, d.replace("-", "")) in W1: q, m = W1[(inst, d.replace("-", ""))]; t = tarfile.open(q); p = [io.BytesIO(t.extractfile(m).read())]   # run_w1 goes before run_v4, as in sel.py
    with gzip.open(p[0], "rt") as f:
        r = csv.reader(f); h = next(r); I = [h.index(c) for c in ("start", "stop", "bin_us", "n_core_m150", "bg_n_m150", "bg_live_s")]
        for x in r:
            if x[0][11:13] in H and float(x[I[2]]) >= 10: X.append([x[i] for i in I])
    if not X: return []
    W, n, b, l = (np.array([float(x[j]) if x[j] else np.nan for x in X]) for j in (2, 3, 4, 5)); W = W * 1e-6
    with np.errstate(divide="ignore", invalid="ignore"): lam = b / l * W; lfa = (logsf(n, lam) + np.log(YR / W)) / math.log(10)
    out = []
    for j in np.flatnonzero((lam > 0) & (lfa <= -2)):
        u, v = met(X[j][0], EPOCH[s]) - 1, met(X[j][1], EPOCH[s]) + 1
        if any(q > u and p < v for p, q in H[X[j][0][11:13]]): out.append([inst, d, X[j][0][11:13], X[j][0], X[j][1], "%.3f" % lfa[j]])
    return out
if __name__ == "__main__":
    D = collections.defaultdict(dict)
    for r in csv.DictReader(open(sys.argv[1])):
        if r["gaps"]: D[(r["inst"], r["day"])][r["hour"]] = [tuple(map(float, x.split(":"))) for x in r["gaps"].split(";")]
    n = collections.Counter(); H = collections.defaultdict(set)
    with open(sys.argv[2], "w") as o, Pool(int(sys.argv[3])) as p:
        w = csv.writer(o); w.writerow("inst day hour start stop log10_fa_m".split())
        for R in p.imap_unordered(day, [(*k, v) for k, v in sorted(D.items())]):
            w.writerows(R)
            for r in R: n[r[0]] += 1; H[r[0]].add(tuple(r[1:3]))
    print("days with a gap", len(D), "candidates next to one", dict(n), "in hours", {k: len(v) for k, v in H.items()})
