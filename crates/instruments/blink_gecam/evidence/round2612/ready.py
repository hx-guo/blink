"""Is every day of the backlog and every hour of the rerun lists done? Prints what is missing; exit 0 only if nothing is."""
import collections, glob, os, sys, tarfile
def hours(d):
    H = collections.defaultdict(set)
    for b in glob.glob(d + "/bundle_*.tar"):
        if "smoke" in b: continue
        with tarfile.open(b) as t:
            for m in t.getmembers():
                if m.name.endswith("/hours.txt"): H[tuple(m.name.strip("./").split("/")[:2])] |= set(t.extractfile(m).read().decode().strip().split(","))
    return H
done = set(); miss = {}
for p in glob.glob("run_w1/*/*.tar"):
    i, n = p.split("/")[1:]
    with tarfile.open(p) as t: done |= {(i, m.split("/")[0] if n.startswith("bundle") else n[:8]) for m in t.getnames() if m.endswith("_hours.json")}
T = {(a, b.replace("-", "")) for g in "smlxah" for a, b in (l.split()[:2] for l in open("tasks_%s.txt" % g))}; miss["backlog days"] = sorted(T - done)
H = hours("run_rerun")
for f in ["rerun_0.txt", "rerun_1.txt", "rerun_2.txt", "gaprun_0.txt", "gaprun_1.txt", "cpdver_0.txt", "filererun.txt"]: miss[f] = [l.split() for l in open(f) if not set(l.split()[2].split(",")) <= H[(l.split()[0], l.split()[1].replace("-", ""))]]
P = hours("run_patch"); w1 = done
for k, v in list(H.items()): P[k] = P[k] | v   # a later rerun covers a patch hour as well
for c in "smx": miss["patch_" + c] = [l.split() for l in open("patch_%s.txt" % c) if (l.split()[0], l.split()[1].replace("-", "")) not in w1 and not set(l.split()[2].split(",")) <= P[(l.split()[0], l.split()[1].replace("-", ""))]]
part = glob.glob("run_w1/*/*.part"); print({k: len(v) for k, v in miss.items()}, "being written", len(part), "todo", sum(1 for l in open("todo.txt") if l.strip()))
for k, v in miss.items():
    if 0 < len(v) <= 8: print("  ", k, v)
sys.exit(any(miss.values()))
