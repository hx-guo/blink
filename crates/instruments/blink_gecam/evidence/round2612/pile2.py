"""Time-stamp piles per hour file. usage: py.sh pile2.py <todo|v4> <shard> <shards> <processes>
Rule under test: one detector cannot give 3 or more events on one time stamp (dead time 4 us; 2 = the two gain records of one photon).
The producer marks events whose sub-second time is lost with FLAG 2 (12 for low gain; 0 and 10 are normal): flagged = events with
such a FLAG, flag_only / run_only = events where FLAG and the run rule disagree, other_flags = any other FLAG value.
Two detectors are read for every hour; if either has such a run, or for 2% of the hours as a control, all detectors are read.
out ana/pile2_<set>_<shard>.csv, and .jsonl with the affected whole seconds (MET) of each hour. Days already listed are not redone."""
import csv, glob, json, os, re, sys, zlib
from multiprocessing import Pool
import numpy as np
from astropy.io import fits
A = {"gecam-a": "/gecamfs/Archived-DATA/GSDC/LEVEL1/daily/%s/%s/%s/GECAM_A/", "gecam-b": "/gecamfs/Archived-DATA/GSDC/LEVEL1/daily/%s/%s/%s/GECAM_B/", "gecam-c": "/gecamfs/hebs/Archived-DATA/GSDC/LEVEL1/daily/%s/%s/%s/"}
T4 = "/scratchfs2/gecam/guohx/team2610/gecam/run_v4/"
HEAD = "inst day hour file n_versions n_events n_det det_read runs2 runs3_9 runs10_99 runs100 max_run not_whole_second bad_seconds bad_live_s gti_s ev_in_runs flagged flag_only run_only other_flags pairs_est control".split()
def times(f, x):
    fmt = {"D": ">f8", "E": ">f4", "I": ">i2", "J": ">i4", "B": "u1", "L": "S1", "X": "u1"}
    dt = np.dtype([(c.name, fmt[c.format[-1]]) for c in x.columns]); assert dt.itemsize == x.header["NAXIS1"]
    n, off = x.header["NAXIS2"], x.fileinfo()["datLoc"]; out, fl = [], []
    with open(f, "rb", buffering=0) as g:
        g.seek(off)
        while n > 0:
            d = np.fromfile(g, dtype=dt, count=min(n, 4000000))
            if not len(d): break
            out.append(d["TIME"].astype(float)); fl.append(d["FLAG"].copy()); n -= len(d)
    return (np.concatenate(out), np.concatenate(fl)) if out else (np.zeros(0), np.zeros(0, "u1"))
def one(k):
    inst, day = k; best = {}; out = []
    for f in glob.glob(A[inst] % tuple(day.split("-")) + "GRD_*/*.fits"):
        m = re.search(r"_evt_\d{6}_(\d\d)\d*_v(\d+)\.fits$", f.lower())
        if m: best.setdefault(m[1], []).append((int(m[2]), f))
    for h, fs in sorted(best.items()):
        big = max(os.path.getsize(f) for _, f in fs); f = max(x for x in fs if os.path.getsize(x[1]) >= .99 * big)[1]
        row = dict.fromkeys(HEAD, 0); row.update(inst=inst, day=day, hour=h, file=os.path.basename(f), n_versions=len(fs)); sec = set(); per = {}
        try:
            with fits.open(f, memmap=True) as H:
                ev = [x for x in H if x.name.startswith("EVENTS")]; row["n_events"] = sum(x.header["NAXIS2"] for x in ev); row["n_det"] = len(ev)
                G = [(float(a[0]), float(a[1])) for x in H if x.name.startswith("GTI") for a in x.data]; row["gti_s"] = round(sum(b - a for a, b in G), 1)
                live = [i for i, x in enumerate(ev) if x.header["NAXIS2"] > 100]; first = [live[i] for i in sorted({0, len(live) // 2})] if live else []
                row["control"] = int(zlib.crc32((inst + day + h).encode()) % 50 == 0); todo = list(first); done = set(); pairs = 0.
                while todo:
                    i = todo.pop(0); done.add(i); t, fl = times(f, ev[i])
                    e = np.r_[0, np.flatnonzero(np.diff(t)) + 1, len(t)]; L = np.diff(e); s = t[e[:-1]]; b = L >= 3; row["det_read"] += 1; row["runs2"] += int((L == 2).sum())
                    c = np.bincount(fl, minlength=256); row["flagged"] += int(c[2] + c[12]); row["other_flags"] += int(len(t) - c[0] - c[10] - c[2] - c[12])
                    if c[2] + c[12] or b.any():
                        m = (fl == 2) | (fl == 12); p = np.repeat(b, L); row["flag_only"] += int((m & ~p).sum()); row["run_only"] += int((p & ~m).sum())
                        for a in np.unique(np.floor(t[m & ~p])).tolist(): sec.add(int(a)); per.setdefault(int(a), 0)
                    if b.any():
                        l = L[b]; q = s[b]; row["runs3_9"] += int((l < 10).sum()); row["runs10_99"] += int(((l > 9) & (l < 100)).sum()); row["runs100"] += int((l > 99).sum())
                        row["max_run"] = max(row["max_run"], int(l.max())); row["not_whole_second"] += int((q % 1 != 0).sum()); row["ev_in_runs"] += int(l.sum())
                        for a, c in zip(np.floor(q).tolist(), l.tolist()): sec.add(int(a)); per[int(a)] = per.get(int(a), 0) + c
                    if not todo and len(done) == len(first) and (row["max_run"] or row["flagged"] or row["control"]): todo = [i for i in live if i not in done]
                row["pairs_est"] = "%.3g" % (sum(float(c) ** 2 for c in per.values()) / 2)
                row["bad_seconds"] = len(sec); row["bad_live_s"] = round(sum(max(0., min(b, c + 1) - max(a, c)) for c in sec for a, b in G), 1)
        except Exception as e: row["file"] = "ERR " + repr(e)[:80]
        out.append((row, {"inst": inst, "day": day, "hour": h, "sec": {str(c): per[c] for c in sorted(per)}} if sec else None))
    return k, out
if __name__ == "__main__":
    which, w, ws, np_ = sys.argv[1], *map(int, sys.argv[2:5]); P = "ana/pile2_%s_%d" % (which, w)
    if which == "todo":
        K = sorted({tuple(l.split()[:2]) for g in "smlxah" for l in open("tasks_%s.txt" % g)}); assert len(K) == 789
        M = {i: open("run_w1/%s/merged.txt" % i).read() for i in A}; K.sort(key=lambda k: k[1].replace("-", "") in M[k[0]])
    else:
        K = sorted({(p.split("/")[-3], json_day) for p in glob.glob(T4 + "*/*/*_hours.json") for d in [os.path.basename(p)[:8]] for json_day in ["%s-%s-%s" % (d[:4], d[4:6], d[6:])]}, key=lambda k: zlib.crc32(repr(k).encode()))
    K = K[w::ws]; new = not os.path.exists(P + ".csv"); have = set() if new else {(r["inst"], r["day"]) for r in csv.DictReader(open(P + ".csv"))}
    with open(P + ".csv", "a") as f, open(P + ".jsonl", "a") as g, Pool(np_) as p:
        W = csv.DictWriter(f, HEAD)
        if new: W.writeheader()
        for k, r in p.imap_unordered(one, [k for k in K if k not in have]):
            W.writerows(x for x, _ in r); g.writelines(json.dumps(y) + "\n" for _, y in r if y); f.flush(); g.flush()
    print("days", len(K), "END")
