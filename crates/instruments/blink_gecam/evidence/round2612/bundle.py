"""Merge finished day tars into run_w1/<inst>/bundle_main.tar (members "<day>/<file>"), then remove those day tars.
A day is merged only if every running worker of its task list is already past it, so nobody can redo it. usage: bundle.py [--all]
--all: no worker.sh job is running any more (the caller has checked hep_q); merge everything."""
import glob, os, shutil, sys, tarfile
R = "run_w1/"; NW = {"s": 5, "m": 4, "l": int(open("nw_l").read()) if os.path.exists("nw_l") else 1}
part = {}
for p in glob.glob(R + "*/*.part"):
    w = open(p).read().split()
    if w and w[0] == "running": part.setdefault(w[1][0], []).append((p.split("/")[1], os.path.basename(p)[:8]))
take = {}
for g in "sml":
    L = [(a, b.replace("-", "")) for a, b in (l.split() for l in open("tasks_%s.txt" % g))]
    ix = {k: i for i, k in enumerate(L)}
    if "--all" in sys.argv: lim = len(L)
    elif len(part.get(g, [])) == NW[g]: lim = min(ix[k] for k in part[g])
    else: print("group", g, "workers between days, skipped"); continue
    for k in L[:lim]:
        if os.path.exists(R + "%s/%s.tar" % k): take.setdefault(k[0], []).append(k[1])
for inst, days in take.items():
    b = R + inst + "/bundle_main.tar"; tmp = b + ".tmp"
    if os.path.exists(b): shutil.copyfile(b, tmp)
    with tarfile.open(tmp, "a") as o:
        for d in days:
            with tarfile.open(R + "%s/%s.tar" % (inst, d)) as t:
                for m in t.getmembers():
                    if m.isfile():
                        f = t.extractfile(m); m.name = d + "/" + os.path.basename(m.name); o.addfile(m, f)
    with tarfile.open(tmp) as c: have = {n for n in c.getnames()}
    assert all(d + "/" + d + s in have for d in days for s in ("_hours.json", "_pool.csv.gz", "_vec.jsonl.gz")), inst
    os.replace(tmp, b)
    for d in days: os.remove(R + "%s/%s.tar" % (inst, d))
    print(inst, "merged", len(days))
