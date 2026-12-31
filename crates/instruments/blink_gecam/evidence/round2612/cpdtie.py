"""CPD hours that auditfiles.py calls wrong and cpdver.py did not list: what the versions look like."""
import collections, csv, datetime as dt, os
from gevfile import versions, choose
V = {(r["inst"], r["day"], r["hour"]) for r in csv.DictReader(open("ana/cpdver.csv"))}; n = collections.Counter(); ex = collections.defaultdict(list)
for r in csv.DictReader(open("ana/audit_part.csv")):
    k = (r["inst"], r["day"], r["hour"])
    if r["cpd_ok"] != "0" or k in V: continue
    v = versions(k[0][-1], "c", dt.datetime.strptime(k[1] + k[2], "%Y%m%d%H")); top = v[-1][0]; T = [x for x in v if x[0] == top]; c = choose(v)
    t = "highest version has %d files, chosen is %s" % (len(T), "one of them" if any(x[2] == c for x in T) else "an older version"); n[t] += 1; ex[t].append((k[1], k[2], [(os.path.basename(x[2])[11:-5], x[1], "*" if x[2] == c else "") for x in v]))
for t in n: print(t, n[t]); [print("   ", e) for e in ex[t][:4]]
