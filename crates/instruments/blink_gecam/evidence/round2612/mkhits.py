"""pile0.csv -> hits.txt (hours with a whole-second hit, or unreadable) and controls: 1 of 500 other hours. Lines: inst day hh,hh"""
import csv, collections, zlib
D = collections.defaultdict(list); n = [0, 0]
for r in csv.DictReader(open("ana/pile0.csv")):
    h = int(r["hits"]) > 0 or r["error"] != ""; c = not h and zlib.crc32((r["inst"] + r["day"] + r["hour"]).encode()) % 500 == 0
    if h or c: D[(r["inst"], r["day"])].append(r["hour"]); n[c] += 1
with open("hits.txt", "w") as f: f.writelines("%s %s %s\n" % (*k, ",".join(v)) for k, v in sorted(D.items()))
print("days", len(D), "hit or unreadable hours", n[0], "control hours", n[1])
