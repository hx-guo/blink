"""Hour of the change of the GECAM-C thresholds, and what the start date does to the numbers. usage: py.sh cfgh.py <catalogue tag>"""
import csv, gzip, sys, datetime as dt, numpy as np
from gev import find, tables, ladder
from scipy.stats import beta
def state(d, h):
    f = find("c", "g", dt.datetime.strptime(d + "%02d" % h, "%Y-%m-%d%H"))
    if not f: return print(d, h, "no file")
    a, n, lo, hi = ladder(f); P = []; E = []; X = []
    for det, tab in tables(f):
        if tab is None or len(tab) < 1000: P.append(-1); E.append(-1); X.append(0); continue
        q = np.array(tab[:400000]); q = q[(q["EVT_TYPE"] == 1) & (q["GAIN_TYPE"] == 0)]; pi = q["PI"].astype(int); p = int(np.percentile(pi, 1)); P.append(p); E.append(round(float(lo[p]))); ph = q["TIME"].astype(float) % 1
        k = lambda u, v: ((ph >= u) & (ph < v)).sum() / (v - u) / max(((ph >= .3) & (ph < .6)).sum() / .3, 1); X.append(round(max(k(.0012, .0018), k(.9037, .9047)), 1))
    print(d, "%02d" % h, f.split("/")[-1][-7:-5], "PI 1%", P, "keV", E, "phase excess", X, "EBOUNDS", lo[:3].round(1).tolist(), flush=True)
for d, H in (("2022-09-23", (12,)), ("2022-09-26", (0, 6, 12, 16, 20, 23)), ("2022-09-27", (0, 3, 6, 12, 18)), ("2022-09-30", (6, 12, 18, 23)), ("2022-10-01", (0, 6)), ("2022-10-13", (12,)), ("2022-10-14", (0, 6, 12, 18, 23)), ("2022-10-15", (0,))):
    for h in H: state(d, h)
T = sys.argv[1]; R = list(csv.DictReader(gzip.open("ana/%s_c_catalog.csv.gz" % T, "rt"))); W = {r["start"]: r for r in csv.DictReader(gzip.open("ana/%s_c_ww.csv.gz" % T, "rt"))}; L = [r for i in range(4) for r in csv.DictReader(open("ana/%s_c_%d_ledger.csv" % (T, i)))]
for b in ("2000-01-01", "2022-09-13", "2022-09-27", "2022-10-01", "2022-10-11", "2022-10-15"):
    q = [r for r in R if r["start"][:10] >= b]; w = [W[r["start"]] for r in q if r["start"] in W and W[r["start"]]["cov"] == "1"]; k = sum(x["assoc"] == "1" for x in w); n = len(w); ch = sum(float(x["chance"] or 0) for x in w); s = sum(float(r["searched_s"]) for r in L if r["day"] >= b.replace("-", "")) / 86400
    print("from", b, "events", len(q), "days live %.1f" % s, "rate %.3f +- %.3f /d" % (len(q) / s, len(q) ** .5 / s), "lightning %d/%d = %.1f %% [%.1f, %.1f], chance %.1f" % (k, n, 100 * k / n, 100 * beta.ppf(.16, k, n - k + 1), 100 * beta.ppf(.84, k + 1, n - k), ch))
