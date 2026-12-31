"""S4 with the exact CPD live time; rule in gecam.md section 13. usage: py.sh exactcpd.py <tag in> <tag out> <processes>
Reads ana/<in>_<sat>_<i>_rows.csv.gz, writes the same tables as <out> with cpd_env corrected (cpd_env_recorded, cpd_factor added) and
ana/<out>_cpd.csv, one line per candidate with fa_m <= 1e-3 and CPD data."""
import collections, csv, datetime as dt, glob, gzip, os, shutil, sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
import numpy as np
from gev import EPOCH, cut, find, tables
from pilecand import met
from exactlive import READ, blanks, heads, length, minus
HEAD = "inst start stop w9 n_acd_bg counted live_exact factor gaps own_blanks undecided grd_factor".split()
def one(T, r):
    e = EPOCH[r["inst"][-1]]; u, v = met(r["start"], e), met(r["stop"], e); t0 = u + float(r["delay_us"]) * 1e-6; t1 = t0 + float(r["bin_us"]) * 1e-6; D = []; lost = set()
    for tab in T:
        x = cut(tab, u - READ, v + READ); x = x[x["EVT_TYPE"] == 1]["TIME"].astype(float); x.sort()
        if len(x) > 2 and r["w9"] == "1":
            _, k, n = np.unique(x, return_inverse=True, return_counts=True); z = n[k] >= 3; lost |= set(np.floor(x[z]).tolist()); x = x[~z]
        D.append(x)
    t = np.sort(np.concatenate(D)) if D else np.empty(0); num = int(((t >= u - 1) & (t <= v + 1)).sum() - ((t >= u) & (t <= v)).sum()); rec = int(float(r["n_acd_bg"]))
    g, own, und = blanks(heads(t), u - READ, v + READ, t0, t1); I = [(u - 1, u), (v, v + 1)]; C = g + ([(s, s + 1) for s in sorted(lost)] if r["w9"] == "1" else []); live = length(minus(I, C))
    f = 2 / max(live, 1e-3) if num == rec and rec > 0 and live < 2 - 1e-9 else 1.; assert f >= 1
    return [r["inst"], r["start"], r["stop"], r["w9"], rec, num, "%.6f" % live, "%.6g" % f, sum(length(I) - length(minus(I, [y])) > 1e-9 for y in g), own, und, r["live_factor"]]
def hour(a):
    k, R = a
    try:
        p = find(k[0][-1], "c", dt.datetime.strptime(k[1] + k[2], "%Y-%m-%d%H")); T = [t for _, t in tables(p) if t is not None]; return [one(T, r) for r in R], None
    except AssertionError: raise
    except Exception as e: return [], (k, len(R), repr(e)[:100])
def many(L):
    with ThreadPoolExecutor(4) as p: return list(p.map(hour, L))
if __name__ == "__main__":
    A, B, P = sys.argv[1:4]; w9 = {(r["inst"], r["start"], r["stop"]): r["w9"] for r in csv.DictReader(open("ana/exact.csv"))}; W = collections.defaultdict(list); F = sorted(glob.glob("ana/%s_[abc]_[0-9]_rows.csv.gz" % A)); O = {}
    for f in F:
        s = "gecam-" + os.path.basename(f)[len(A) + 1]
        for r in csv.DictReader(gzip.open(f, "rt")):
            if float(r["log10_fa_m"]) <= -3 and float(r["cpd_live"]) > 0 and r["cpd_env"] != "nan":
                W[(s, r["start"][:10], r["start"][11:13])].append({**{c: r[c] for c in ("start", "stop", "delay_us", "bin_us", "n_acd_bg", "live_factor")}, "inst": s, "w9": w9.get((s, r["start"], r["stop"]), "0")})
    K = sorted(W.items()); print("candidates", sum(map(len, W.values())), "hours", len(K), flush=True)
    with open("ana/%s_cpd.csv" % B, "w") as o, Pool(int(P)) as p:
        w = csv.writer(o); w.writerow(HEAD)
        for Q in p.imap_unordered(many, [K[i:i + 8] for i in range(0, len(K), 8)]):
            for rows, err in Q:
                w.writerows(rows); O.update({tuple(r[:3]): r for r in rows})
                if err: print("ERR", err, flush=True)
    for f in F:
        q = f.replace("ana/%s_" % A, "ana/%s_" % B); s = "gecam-" + os.path.basename(f)[len(A) + 1]; r = csv.DictReader(gzip.open(f, "rt")); shutil.copy(f.replace("_rows.csv.gz", "_ledger.csv"), q.replace("_rows.csv.gz", "_ledger.csv"))
        with gzip.open(q, "wt") as o:
            H = list(r.fieldnames); H[H.index("window"):] = ["cpd_env_recorded", "cpd_factor", "window"]; w = csv.DictWriter(o, H); w.writeheader()
            for x in r:
                y = O.get((s, x["start"], x["stop"])); g = float(y[7]) if y else 1.; x["cpd_env_recorded"], x["cpd_factor"] = x["cpd_env"], "%.6g" % g
                if g > 1: x["cpd_env"] = "%.6g" % (float(x["cpd_env"]) * g)
                w.writerow(x)
    print("END", len(O))
