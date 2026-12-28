"""Which planned days are done; writes remaining_<s|m|l|x>.txt. usage: status.py"""
import glob, os, tarfile, collections
done = set()
for p in glob.glob("run_w1/*/*.tar"):
    i, n = p.split("/")[1:]
    if n.startswith("bundle"):
        with tarfile.open(p) as t: done |= {(i, m.split("/")[0]) for m in t.getnames() if m.endswith("_hours.json")}
    else: done.add((i, n[:8]))
tot = collections.Counter(); left = collections.Counter()
for g in "smlx":
    L = [l.split() for l in open("tasks_%s.txt" % g)]; r = [l for l in L if (l[0], l[1].replace("-", "")) not in done]
    open("remaining_%s.txt" % g, "w").writelines(" ".join(l) + "\n" for l in r)
    for l in L: tot[l[0]] += 1
    for l in r: left[l[0]] += 1
    print(g, "planned", len(L), "remaining", len(r))
print({k: "%d/%d" % (tot[k] - left[k], tot[k]) for k in tot}, "ALL DONE" if not sum(left.values()) else "")
for p in glob.glob("run_w1/*/*.part"):
    s = open(p).read()
    if "FAILED" in s: print(p, s[:300])
