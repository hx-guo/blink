"""Every searched hour of the state that sel.py uses: did the search read the file of the version rule, and is that file whole?
usage: py.sh auditfiles.py <out.csv> <processes> [stop after n days, test]
grd  : rows of all EVENTS tables = n_events of the ledger (+ events without a time, blink_w9). A direct test of what was read.
pos  : rows with a radius of 100-900 km = n_posatt_samples of the ledger. Direct.
cpd  : the ledger has no count; the file follows from the program: run_v4 took the highest version, every later one the version rule.
short: the FITS tables run past the end of the file. ends: seconds of the GRD GTI inside the hour before the first / after the last row of the chosen file.
late : the chosen file is younger than the search. A file is wrong only if one of grd, pos, cpd differs."""
import collections, csv, datetime as dt, glob, io, json, os, sys, tarfile
from multiprocessing import Pool
import numpy as np
from astropy.io import fits
from gevfile import choose, versions
T = "/scratchfs2/gecam/guohx/team2610/gecam/"; E = {"a": dt.datetime(2019, 1, 1), "b": dt.datetime(2019, 1, 1), "c": dt.datetime(2021, 1, 1)}
def tar(p):
    with tarfile.open(p) as t: return {m.name.strip("./"): (json.load(t.extractfile(m)) if m.name.endswith(".json") else t.extractfile(m).read().decode().strip(), m.mtime) for m in t.getmembers() if m.name.endswith(("_hours.json", "/hours.txt"))}
def state():
    """(inst, yyyymmdd, hh) -> (source, ledger entry, time of the search); the order of sel.py"""
    S = {}
    def put(inst, day, src, j, when, only=None):
        for u in j["hours"]:
            h = "%02d" % u["hour"]
            if only is None or h in only: S[(inst, day, h)] = (src, u, when)
    for i in ("gecam-a", "gecam-b", "gecam-c"):
        for p in glob.glob(T + "run_v4/%s/*/*_hours.json" % i): put(i, os.path.basename(p)[:8], "v4", json.load(open(p)), os.path.getmtime(p))
        for p in glob.glob("run_w1/%s/*.tar" % i):
            for n, (j, t) in tar(p).items():
                if n.endswith("_hours.json"): put(i, os.path.basename(n)[:8], "w1", j, t)
    for d in ("run_patch", "run_rerun"):
        for p in sorted(glob.glob(d + "/bundle_*.tar")):
            if "smoke" in p: continue
            q = tar(p)
            for n, (x, t) in q.items():
                if n.endswith("/hours.txt"): i, y = n.split("/")[-3:-1]; put(i, y, d[4:], q[n[:-9] + y + "_hours.json"][0], q[n[:-9] + y + "_hours.json"][1], set(x.split(",")))
    return S
HEAD = "inst day hour src grd_file grd_versions grd_rows n_events grd_ok pos_file pos_versions pos_rows n_pos pos_ok cpd_file cpd_versions cpd_ok short grd_lack_s cpd_lack_s pos_lack_s cpd_rows late gti_in_hour match pos_used_lack_s pos_any_lack_s error".split()
def match(n, V, k):
    """on a mismatch: the versions whose row count is the recorded one, "raw" = with the rows of impossible radius"""
    out = []
    for v, _, f in V:
        rows, raw = span(f)[0], 0
        if k == "p":
            with fits.open(f) as H: raw = sum(x.header["NAXIS2"] for x in H[1:] if x.name.upper() == "ORBIT_ATTITUDE")
        if n == rows: out.append("v%02d" % v)
        elif raw and n == raw: out.append("v%02d raw" % v)
    return k + ":" + (";".join(out) or "none")
def lack(lo, hi, G): return sum((y - x) if lo is None else max(0, min(y, lo) - x) + max(0, y - max(x, hi)) for x, y in G)
def nopos(T, G):
    """seconds of the intervals G farther than 10 s from every good row (no position there, and the search drops the candidate)"""
    C = []
    for t in np.unique(np.concatenate(T)) if len(T) else ():
        if C and t - 10 <= C[-1][1]: C[-1][1] = t + 10
        else: C.append([t - 10, t + 10])
    return sum(b - a for a, b in G) - sum(max(0, min(b, v) - max(a, u)) for a, b in G for u, v in C)
def good(f):
    with fits.open(f) as H:
        out = []
        for x in H[1:]:
            if x.name.upper() == "ORBIT_ATTITUDE" and x.header["NAXIS2"]: r = np.sqrt(sum(np.asarray(x.data[k], float) ** 2 for k in ("X_WGS84", "Y_WGS84", "Z_WGS84"))); out.append(np.asarray(x.data["TIME"], float)[(r >= 6478137.) & (r <= 7278137.)])
    return out
def span(f):
    """rows, first and last time over the event or position tables, runs past the end of the file"""
    n = 0; lo, hi = [], []; short = 0; G = []
    with fits.open(f, memmap=True, lazy_load_hdus=False) as H:
        size = os.path.getsize(f)
        for x in H:
            if x.name.startswith("GTI"): G += [(float(a[0]), float(a[1])) for a in x.data] if x.header["NAXIS2"] else []
            if not (x.name.startswith("EVENTS") or x.name.upper() == "ORBIT_ATTITUDE") or x.header["NAXIS2"] < 1: continue
            N, W, off = x.header["NAXIS2"], x.header["NAXIS1"], x.fileinfo()["datLoc"]
            if off + N * W > size: short += 1; continue
            c = x.columns.names.index("TIME"); fm = {"D": 8, "E": 4, "I": 2, "J": 4, "K": 8, "B": 1, "L": 1, "X": 1}; o = sum(fm[y.format[-1]] * int(y.format[:-1] or 1) if y.format[-1] != "X" else (int(y.format[:-1] or 1) + 7) // 8 for y in x.columns[:c]) if c else 0
            t = np.ndarray((N,), ">f8", np.memmap(f, "u1", "r", off, (N * W,)), o, (W,)); lo.append(float(t[0])); hi.append(float(t[-1]))
            if x.name.startswith("EVENTS"): n += N
            else:
                r = np.sqrt(sum(np.asarray(x.data[k], float) ** 2 for k in ("X_WGS84", "Y_WGS84", "Z_WGS84"))); n += int(((r >= 6478137.) & (r <= 7278137.)).sum())
    return n, min(lo, default=None), max(hi, default=None), short, G
def one(a):
    (inst, day, h), (src, u, when) = a; s = inst[-1]; hr = dt.datetime.strptime(day + h, "%Y%m%d%H"); m = u.get("metrics") or {}; r = dict.fromkeys(HEAD, ""); r.update(inst=inst, day=day, hour=h, src=src)
    try:
        V = {k: versions(s, k, hr) for k in "gcp"}; F = {k: choose(v) for k, v in V.items()}; I = {k: span(f) if f else (0, None, None, 0, []) for k, f in F.items()}; h0 = (hr - E[s]).total_seconds()
        for k, c in zip("gpc", ("grd", "pos", "cpd")): r[c + "_file"] = os.path.basename(F[k] or ""); r[c + "_versions"] = len(V[k])
        r["grd_rows"], r["n_events"] = I["g"][0], int(m["n_events"]) + int(m.get("events_without_time", 0)); r["grd_ok"] = int(r["grd_rows"] == r["n_events"])
        r["pos_rows"], r["n_pos"] = I["p"][0], int(m["n_posatt_samples"]); r["pos_ok"] = int(r["pos_rows"] == r["n_pos"])
        r["cpd_ok"] = int(src != "v4" or not V["c"] or V["c"][-1][2] == F["c"]); r["match"] = " ".join(match(int(r[c]), V[k], k) for k, c, q in (("g", "n_events", "grd_ok"), ("p", "n_pos", "pos_ok")) if not r[q]); r["short"] = "".join(k for k in "gpc" if I[k][3]); r["cpd_rows"] = I["c"][0]
        G = [(max(x, h0), min(y, h0 + 3600)) for x, y in I["g"][4] if min(y, h0 + 3600) > max(x, h0)]; r["gti_in_hour"] = "%.1f" % sum(y - x for x, y in G)
        for k, c in zip("gcp", ("grd", "cpd", "pos")):
            r[c + "_lack_s"] = "%.1f" % lack(*I[k][1:3], G)
        Q = [good(f) for _, _, f in V["p"]]; r["pos_lack_s"] = "%.1f" % nopos(good(F["p"]) if F["p"] else [], G); r["pos_any_lack_s"] = "%.1f" % nopos([t for q in Q for t in q], G)   # by the rule; with all versions together
        if r["pos_ok"] == 0:   # seconds of the GTI without a position in the version that the search did read: its candidates there were dropped
            q = [f for v, _, f in V["p"] if "v%02d" % v in r["match"].split("p:")[1].replace(" raw", "").split(";")]
            r["pos_used_lack_s"] = "%.1f" % max((nopos(good(f), G) for f in q), default=-1)
        r["late"] = "".join(k for k in "gpc" if F[k] and os.path.getmtime(F[k]) > when)
    except Exception as e: r["error"] = repr(e)[:120].replace(",", ";")
    return [r[c] for c in HEAD]
if __name__ == "__main__":
    S = state(); K = [(k, v) for k, v in sorted(S.items()) if v[1]["status"] == "searched"]; print("hours", len(S), "searched", len(K), collections.Counter(v[0] for _, v in K), flush=True)
    if len(sys.argv) > 3: K = K[::max(1, len(K) // int(sys.argv[3]))]
    n = 0
    with open(sys.argv[1], "w") as f, Pool(int(sys.argv[2])) as p:
        w = csv.writer(f); w.writerow(HEAD)
        for r in p.imap_unordered(one, K, 8):
            w.writerow(r); n += 1
            if n % 4000 == 0: f.flush(); print(n, dt.datetime.now().strftime("%H:%M"), flush=True)
    R = list(csv.DictReader(open(sys.argv[1])))
    for i in ("gecam-a", "gecam-b", "gecam-c"):
        q = [r for r in R if r["inst"] == i]; g = [r for r in q if not r["error"]]; bad = lambda c: sum(r[c] == "0" for r in g)
        print(i, "searched", len(q), "errors", len(q) - len(g), "| wrong grd", bad("grd_ok"), "pos", bad("pos_ok"), "cpd", bad("cpd_ok"), "| several versions g/c/p", *(sum(int(r[c + "_versions"]) > 1 for r in g) for c in ("grd", "cpd", "pos")), "| short", sum(r["short"] != "" for r in g), "no cpd file", sum(r["cpd_versions"] == "0" for r in g), "| late", collections.Counter(r["late"] for r in g),
              "| lack > 2 s g/c/p", *("%d (%.0f s)" % (sum(float(r[c]) > 2 for r in g), sum(float(r[c]) for r in g)) for c in ("grd_lack_s", "cpd_lack_s", "pos_lack_s")))
    P0 = {(r["inst"], r["day"].replace("-", ""), r["hour"]): r["file"] for r in csv.DictReader(open("ana/pile0.csv"))}; print("pile0.csv (gap scan) has another file for", sum(P0.get((r["inst"], r["day"], r["hour"])) not in (r["grd_file"], None) for r in R), "none for", sum((r["inst"], r["day"], r["hour"]) not in P0 for r in R))
    print("position mismatch", collections.Counter((r["inst"], r["src"], "raw rows of the right file" if ("%s raw" % r["pos_file"][-8:-5]) in r["match"] else "another version" if "none" not in r["match"] else "unexplained") for r in R if r["pos_ok"] == "0"))
    q = [r for r in R if r["pos_ok"] == "0"]; print("position version read by the search covers less: hours with > 2 s more missing than now", collections.Counter(r["inst"] for r in q if float(r["pos_used_lack_s"] or 0) - float(r["pos_lack_s"]) > 2), "seconds %.0f" % sum(max(0, float(r["pos_used_lack_s"] or 0) - float(r["pos_lack_s"])) for r in q), "| seconds of GTI without a position: rule", {i: round(sum(float(r["pos_lack_s"]) for r in R if r["inst"] == i and not r["error"])) for i in ("gecam-a", "gecam-b", "gecam-c")}, "all versions together", {i: round(sum(float(r["pos_any_lack_s"]) for r in R if r["inst"] == i and not r["error"])) for i in ("gecam-a", "gecam-b", "gecam-c")}, "hours where the versions together have > 2 s more", sum(float(r["pos_lack_s"]) - float(r["pos_any_lack_s"]) > 2 for r in R if not r["error"]))
    X = [r for r in R if r["error"] or "0" in (r["grd_ok"], r["pos_ok"], r["cpd_ok"])]; [print("BAD", *[r[c] for c in HEAD]) for r in X[:60]]; print("AUDIT_END", len(R), "bad", len(X))
