"""Lists for gapscan.py: gap_v4.txt = hours searched without the rule on empty seconds and still in use: run_v4, and the days of run_w1 done before blink_w4
(no bin.txt); not in run_patch, not in the rerun list. Days of run_w1 still to come use blink_w4;
gap_val.txt = hours with a new-version result to test gapscan.py against."""
import csv, glob, json, tarfile
T = {tuple(l.split()[:2]) for g in "smlxah" for l in open("tasks_%s.txt" % g)}; PA = set(); RR = {tuple(l.split()) for l in open("rerun_hours.txt")}
for p in glob.glob("run_patch/bundle_*.tar"):
    if "smoke" in p: continue
    with tarfile.open(p) as t:
        for m in t.getnames():
            if m.endswith("/hours.txt"): q = m.split("/"); d = q[-2]; PA |= {(q[-3], "%s-%s-%s" % (d[:4], d[4:6], d[6:]), h) for h in t.extractfile(m).read().decode().strip().split(",")}
OLD, NEW = set(), set()   # days of run_w1 by program
for p in glob.glob("run_w1/*/*.tar"):
    with tarfile.open(p) as t:
        i = p.split("/")[1]; b = {}; D = set()
        for m in t.getmembers():
            d = m.name.strip("./").split("/")[0] if "bundle" in p else p.split("/")[-1][:8]
            if m.name.endswith("_hours.json"): D.add(d)
            if m.name.endswith("bin.txt"): b[d] = t.extractfile(m).read().decode().strip()
        for d in D: (NEW if b.get(d) in ("blink_w4", "blink_w9") else OLD).add((i, "%s-%s-%s" % (d[:4], d[4:6], d[6:])))
print("run_w1 days with the rule", len(NEW), "without", len(OLD), {s: sum(k[0] == s for k in OLD) for s in ("gecam-a", "gecam-b", "gecam-c")}); W = [0]
n = [0] * 4; a, b = open("gap_v4.txt", "w"), open("gap_val.txt", "w")
for r in csv.DictReader(open("ana/pile0.csv")):
    k = (r["inst"], r["day"], r["hour"]); l = "%s %s %s %s\n" % (*k, r["file"])
    if k[:2] in T and k[:2] not in OLD: n[0] += 1
    elif k in PA: n[1] += 1; b.write(l)
    elif k in RR: n[2] += 1
    else: n[3] += 1; W[0] += k[:2] in OLD; a.write(l)
print("days with the rule or still to do %d hours, patched %d, rerun %d, to scan %d of which run_w1 %d" % (*n, W[0]))
