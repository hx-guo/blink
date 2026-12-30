"""Lists for gapscan.py: gap_v4.txt = run_v4 hours whose result is still in use (no backlog day, not in run_patch, not in the rerun list);
gap_val.txt = hours with a new-version result to test gapscan.py against."""
import csv, glob, json, tarfile
T = {tuple(l.split()[:2]) for g in "smlxah" for l in open("tasks_%s.txt" % g)}; PA = set(); RR = {tuple(l.split()) for l in open("rerun_hours.txt")}
for p in glob.glob("run_patch/bundle_*.tar"):
    if "smoke" in p: continue
    with tarfile.open(p) as t:
        for m in t.getnames():
            if m.endswith("/hours.txt"): q = m.split("/"); d = q[-2]; PA |= {(q[-3], "%s-%s-%s" % (d[:4], d[4:6], d[6:]), h) for h in t.extractfile(m).read().decode().strip().split(",")}
n = [0] * 4; a, b = open("gap_v4.txt", "w"), open("gap_val.txt", "w")
for r in csv.DictReader(open("ana/pile0.csv")):
    k = (r["inst"], r["day"], r["hour"]); l = "%s %s %s %s\n" % (*k, r["file"])
    if k[:2] in T: n[0] += 1
    elif k in PA: n[1] += 1; b.write(l)
    elif k in RR: n[2] += 1
    else: n[3] += 1; a.write(l)
print("backlog days %d hours, patched %d, rerun %d, run_v4 in use %d" % tuple(n))
