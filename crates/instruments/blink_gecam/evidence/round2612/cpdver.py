"""Hours of run_v4 whose CPD file is not the one of the present version rule and that no patch or rerun covers. usage: py.sh cpdver.py <out>"""
import collections, csv, glob, gzip, os, re, sys, tarfile
from concurrent.futures import ThreadPoolExecutor
AB = "/gecamfs/Archived-DATA/GSDC/LEVEL1/daily/"; C = "/gecamfs/hebs/Archived-DATA/GSDC/LEVEL1/daily/"; V4 = "/scratchfs2/gecam/guohx/team2610/gecam/run_v4/"
done = collections.defaultdict(set)
for p in glob.glob("run_patch/bundle_*.tar") + glob.glob("run_rerun/bundle_*.tar"):
    if "smoke" in p: continue
    with tarfile.open(p) as t:
        for m in t.getmembers():
            if m.name.endswith("/hours.txt"): q = m.name.strip("./").split("/"); done[(q[0], q[1])] |= set(t.extractfile(m).read().decode().strip().split(","))
w1 = {(i, l.strip()) for i in ("gecam-a", "gecam-b", "gecam-c") for l in open("run_w1/%s/merged.txt" % i)}
def day(k):
    i, d = k; P = "%s/%s/%s/" % (d[:4], d[4:6], d[6:]); D = C + P + "CPD_EVT" if i == "gecam-c" else AB + P + "GECAM_" + i[-1].upper() + "/CPD_evt"; V = collections.defaultdict(list); out = []
    for f in (os.scandir(D) if os.path.isdir(D) else ()):
        m = re.search(r"_evt_%s_(\d\d)\d*_v(\d+)\.fits$" % d[2:], f.name)
        if m: V[m[1]].append((int(m[2]), f.stat().st_size))
    for h, v in sorted(V.items()):
        big = max(s for _, s in v); old = max(v); new = max(x for x in v if x[1] >= .99 * big)
        if old[0] != new[0] and h not in done.get(k, ()): out.append((i, d, h, old[0], old[1], new[0], new[1]))
    return out
K = [(p.split("/")[-3], p.split("/")[-1][:8]) for p in glob.glob(V4 + "gecam-*/*/*_hours.json")]; K = [k for k in K if k not in w1]; print("run_v4 days in use", len(K))
with ThreadPoolExecutor(8) as p: R = [x for y in p.map(day, sorted(K)) for x in y]
with open(sys.argv[1], "w") as f: w = csv.writer(f); w.writerow("inst day hour old_v old_size new_v new_size".split()); w.writerows(R)
H = {(x[0], x[1], x[2]) for x in R}; print("hours", len(R), collections.Counter(x[0] for x in R), "old file smaller than half:", sum(x[4] < .5 * x[6] for x in R), R[:4])
for s in "abc":
    for t, f in (("catalogue", "ana/e11_%s_catalog.csv.gz"), ("selected before", "ana/e11_%s_selected.csv.gz")): print(s, t, [(r["start"][:19], r["tgf"][:10], r["cpd_env"]) for r in csv.DictReader(gzip.open(f % s, "rt")) if ("gecam-" + s, r["start"][:10].replace("-", ""), r["start"][11:13]) in H][:40])
