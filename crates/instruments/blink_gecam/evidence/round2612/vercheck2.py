"""Do the GRD files of ana/pile0.csv follow the version rule, for every hour with a candidate; which CPD hours used by exactcpd change."""
import csv, collections, datetime as dt, os
from concurrent.futures import ThreadPoolExecutor
import gev, gev_before as old
P = {(r["inst"], r["day"], r["hour"]): r["file"] for r in csv.DictReader(open("ana/pile0.csv"))}
def t(k): return dt.datetime.strptime(k[1] + k[2], "%Y-%m-%d%H")
G = sorted({(r["inst"], r["start"][:10], r["start"][11:13]) for r in csv.DictReader(open("ana/exact.csv"))}); C = sorted({(r["inst"], r["start"][:10], r["start"][11:13]) for r in csv.DictReader(open("ana/e12_cpd.csv"))})
with ThreadPoolExecutor(8) as p:
    g = list(p.map(lambda k: gev.find(k[0][-1], "g", t(k)), G)); c = list(p.map(lambda k: (old.find(k[0][-1], "c", t(k)), gev.find(k[0][-1], "c", t(k))), C))
bad = [(k, P.get(k), f and os.path.basename(f)) for k, f in zip(G, g) if P.get(k) != (f and os.path.basename(f))]
print("GRD hours", len(G), "differ from pile0", len(bad), collections.Counter(b[0][0] for b in bad), bad[:4])
ch = [k for k, (a, b) in zip(C, c) if a != b]; print("CPD hours of exactcpd", len(C), "file changes", len(ch), collections.Counter(k[0] for k in ch))
open("ana/cpd_changed.txt", "w").writelines("%s %s %s\n" % k for k in ch)
