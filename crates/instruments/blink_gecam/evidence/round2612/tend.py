"""One step of the GECAM backlog: run it again every few hours until it prints ALL DONE.
  ./py.sh tend.py [--dry]
Removes held jobs of its own and raises their memory class, frees the days of dead jobs, bundles finished days,
then fills the queue up to 15 jobs: todo.txt first, then missing patch hours, then day workers with blink_w4."""
import collections, glob, json, os, re, shutil, subprocess, sys, tarfile
R = "/scratchfs2/gecam/guohx/round2612/gecam/"; os.chdir(R); DRY = "--dry" in sys.argv
HEP = "/afs/ihep.ac.cn/soft/common/sysgroup/hep_job/bin/"; BIN = R + "bin/blink_w4"; CAP = 15
HOURS = {"s": .7, "m": .7, "l": .9, "x": 2.5, "a": 5., "h": 30.}; PLACES = {"s": 12000, "m": 18000, "l": 24000, "x": 36000, "a": 30000, "h": 36000}
LONG = "axh"   # groups submitted with -wt mid (100 h for hxmt; the default is 24 h)
MEM = dict(PLACES)
if os.path.exists("mem.json"): MEM.update(json.load(open("mem.json")))
run = lambda *a: subprocess.run([HEP + a[0], *a[1:]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True).stdout
q = run("hep_q", "-u", "guohx")
# The scheduler drops out at times: a short list would make live jobs look dead. Two complete, equal answers are needed.
import time
ids = lambda q: {l.split()[0] for l in q.splitlines() if re.match(r"\d+\.\d+\s", l) and R in l}
time.sleep(20); q2 = run("hep_q", "-u", "guohx")
if any("jobs;" not in x or "ERROR" in x or "can not connect" in x for x in (q, q2)): sys.exit("hep_q output incomplete, nothing done")
if ids(q) != ids(q2): sys.exit("two hep_q answers differ, nothing done, run again: %s" % sorted(ids(q) ^ ids(q2)))
mine = set(open("jobids.txt").read().split()); jobs = []; lost = []   # id, state, script, args
for l in q.splitlines():
    w = l.split()
    if w and w[0].split(".")[0] in mine and w[5] not in ("X", "C"): k = next(i for i, x in enumerate(w) if x.endswith(".sh")); jobs.append((w[0].split(".")[0], w[5], os.path.basename(w[k]), w[k+1:]))
lost = [l for l in q.splitlines() if R in l and l.split()[0].split(".")[0] not in mine]
if lost: print("jobs of this line missing from jobids.txt, added:", *lost, sep="\n"); open("jobids.txt", "a").writelines(l.split()[0].split(".")[0] + "\n" for l in lost); sys.exit("run again")
for j in [j for j in jobs if j[1] == "H"]:
    print("held:", j)
    if DRY: continue
    print(run("hep_rm", j[0]).strip()); jobs.remove(j)
    g = j[3][-1][0]
    if j[2] in ("worker3.sh", "worker4.sh"): MEM[g] = int(MEM[g] * 1.5); json.dump(MEM, open("mem.json", "w"))
    elif j[2] == "patch_hours.sh": print("  patch job: its days go back to the patch list")
tags = {j[3][-1] for j in jobs if j[2].startswith(("worker", "skipday"))}   # skipday.sh locks its days the same way
for p in glob.glob("run_w1/*/*.part"):
    w = open(p).read().split()
    if w[:1] == ["running"] and w[1] not in tags:
        print("day of a dead job freed:", p, w[1])
        hours = (time.time() - time.mktime(time.strptime(w[3][:19], "%Y-%m-%dT%H:%M:%S"))) / 3600
        if hours > 4:   # it did not fit into 24 h: group h, or it would be killed again and again
            i, d = p.split("/")[1], os.path.basename(p)[:8]; line = "%s %s-%s-%s" % (i, d[:4], d[4:6], d[6:]); print("  to group h:", line)
            if not DRY:
                if line not in open("tasks_h.txt").read().splitlines(): open("tasks_h.txt", "a").write(line + "\n")
                for f in ("tasks_s.txt", "tasks_m.txt", "tasks_l.txt", "tasks_x.txt", "tasks_a.txt", "run_a.txt"):   # new file, running workers keep the old one
                    old = open(f).readlines(); new = [l for l in old if " ".join(l.split()[:2]) != line]
                    if new != old: open(f + ".tmp", "w").writelines(new); os.replace(f + ".tmp", f)
        if not DRY: os.remove(p)
    elif w[:1] == ["FAILED"]: print("FAILED:", p, " ".join(w)[:200])
# merged.txt first, whatever is running: worker3.sh skips the days listed in it
if not DRY:
    for inst in ("gecam-a", "gecam-b", "gecam-c"):
        D = "run_w1/%s/" % inst; d = set()
        for p in glob.glob(D + "bundle_*.tar"):
            with tarfile.open(p) as t: N = set(t.getnames())
            d |= {n[:8] for n in N if n.endswith("_hours.json") and all(n[:-11] + x in N for x in ("_pool.csv.gz", "_vec.jsonl.gz"))}
        with open(D + "merged.tmp", "w") as f: f.writelines(x + "\n" for x in sorted(d))
        os.replace(D + "merged.tmp", D + "merged.txt")
        for x in sorted(d):
            if os.path.exists(D + x + ".tar"): print("done twice, the bundle has it, day file removed:", D + x + ".tar"); os.remove(D + x + ".tar")
            if os.path.exists(D + x + ".part"): print("being done again:", D + x + ".part", open(D + x + ".part").read().strip())
# bundle: worker.sh (old) does not know merged.txt, so wait until none is left
if not DRY and not any(j[2] == "worker.sh" for j in jobs):
    for inst in ("gecam-a", "gecam-b", "gecam-c"):
        D = "run_w1/%s/" % inst; days = sorted(os.path.basename(p)[:8] for p in glob.glob(D + "[0-9]*.tar"))
        b = D + "bundle_main.tar"; names = set()
        if os.path.exists(b):
            with tarfile.open(b) as t: names = set(t.getnames())
        if days:
            if os.path.exists(b): shutil.copyfile(b, b + ".tmp")
            with tarfile.open(b + ".tmp", "a") as o:
                for d in days:
                    if d + "/" + d + "_hours.json" in names: continue   # never mix two runs of one day
                    with tarfile.open(D + d + ".tar") as t:
                        for m in t.getmembers():
                            if not m.isfile(): continue
                            f = t.extractfile(m); m.name = d + "/" + os.path.basename(m.name)
                            if m.name not in names: o.addfile(m, f)
            with tarfile.open(b + ".tmp") as t: names = set(t.getnames())
            assert all(d + "/" + d + s in names for d in days for s in ("_hours.json", "_pool.csv.gz", "_vec.jsonl.gz")), inst
            os.replace(b + ".tmp", b)
        if names:
            with open(D + "merged.txt") as f: old = set(f)
            with open(D + "merged.tmp", "w") as f: f.writelines(sorted(old | {n[:8] + "\n" for n in names if n.endswith("_hours.json")}))
            os.replace(D + "merged.tmp", D + "merged.txt")
        for d in days: os.remove(D + d + ".tar")
        print(inst, "bundled", len(days))
# what is done, by which binary
done, w4 = set(), set()
for p in glob.glob("run_w1/*/*.tar"):
    i, n = p.split("/")[1:]
    with tarfile.open(p) as t:
        for m in t.getmembers():
            d = m.name.split("/")[0] if n.startswith("bundle") else n[:8]
            if m.name.endswith("_hours.json"): done.add((i, d))
            if m.name.endswith("bin.txt") and t.extractfile(m).read().strip() == b"blink_w4": w4.add((i, d))
busy = {tuple(p.split("/")[1:]) for p in glob.glob("run_w1/*/*.part")}; busy = {(i, d[:8]) for i, d in busy}
T = {g: [(a, b.replace("-", "")) for a, b in (l.split()[:2] for l in open("tasks_%s.txt" % g))] for g in "smlxah"}
left = {g: [k for k in T[g] if k not in done] for g in T}; n_left = sum(map(len, left.values()))
print("days left", {g: len(v) for g, v in left.items()}, "of", sum(map(len, T.values())), {s: sum(k[0] == s for v in left.values() for k in v) for s in ("gecam-a", "gecam-b", "gecam-c")})
x_old = any(j[2] == "worker2.sh" for j in jobs)
# patch hours: not needed for days searched with blink_w4, which include the days that worker3 still has to do
have = set()
for p in glob.glob("run_patch/bundle_*.tar"):
    with tarfile.open(p) as t: have |= {tuple(n.strip("./").split("/")[:2]) for n in t.getnames() if n.endswith("_hours.json")}
later = {k for g, v in left.items() for k in v if not (g == "x" and x_old)}   # a day being done now is searched with blink_w4 as well
miss = {c: [l for l in open("patch_%s.txt" % c) if (l.split()[0], l.split()[1].replace("-", "")) not in have | w4 | later] for c in "smx"}
patching = [j for j in jobs if j[2] == "patch_hours.sh"]
print("patch days left", {c: len(v) for c, v in miss.items()}, "running", [j[3][-1] for j in patching])
def submit(mem, cpu, log, script, args, wt=()):
    if script == "worker4.sh": wt = ("-wt", "mid")
    if DRY: print("would submit", mem, log, script, args); jobs.append(("0", "I", script, args)); return True
    o = run("hep_sub", "-g", "hxmt", *wt, "-cpu", str(cpu), "-mem", str(mem), "-o", "logs/%s.out" % log, "-e", "logs/%s.err" % log, R + script, "-argu", *args)
    m = re.search(r"cluster (\d+)\.", o)
    if not m: print("submit failed:", log, o[:200]); return False
    open("jobids.txt", "a").write(m[1] + "\n"); jobs.append((m[1], "I", script, args)); print("submitted", m[1], log, mem); return True
todo = [l for l in open("todo.txt").read().splitlines() if l.strip()]
while todo and len(jobs) < CAP:
    mem, cpu, log, script, *args = todo[0].split()
    if not submit(mem, cpu, log, script, args): break
    todo.pop(0)
    if not DRY: open("todo.txt", "w").writelines(l + "\n" for l in todo)
n = int(open("serial").read()) if os.path.exists("serial") else 20
def serial():   # on disk before the job exists: a tag must never be used twice
    global n
    n += 1
    if not DRY: open("serial", "w").write(str(n))
ok = True
if not patching:
    for c in "smx":
        if miss[c] and len(jobs) < CAP and ok:
            serial(); f = R + "patch_run_%s%d.txt" % (c, n)
            if not DRY: open(f, "w").writelines(miss[c])
            ok = submit({"s": 10000, "m": 22000, "x": 41000}[c], 1, "p%s%d" % (c, n), "patch_hours.sh", [BIN, f, "0", "1", "%s%d" % (c, n)])
count = lambda g: sum(j[2].startswith("worker") and j[3][-1][0] == g for j in jobs)
while len(jobs) < CAP and ok:
    free = {g: len([k for k in left[g] if k not in busy]) for g in left}
    G = [g for g in left if free[g] > count(g) - len([1 for j in jobs if j[2] == "worker.sh" and j[3][-1][0] == g]) and not (g == "x" and x_old)]
    if not G: break
    g = "h" if "h" in G else max(G, key=lambda g: free[g] * HOURS[g] / (count(g) + 1)); serial()   # h first: the longest days
    ok = submit(MEM[g], 1, "w_%s%d" % (g, n), "worker4.sh" if g in "axh" else "worker3.sh", [BIN, R + ("run_a.txt" if g == "a" else "tasks_%s.txt" % g), "%s%d" % (g, n)], ("-wt", "mid") if g in LONG else ())
print("jobs", len(jobs), collections.Counter(j[2] + ":" + j[3][-1][0] if j[2].startswith("worker") else j[2] for j in jobs), "todo", len(todo), "files", sum(len(f) + len(d) for _, d, f in os.walk(".")))
if not n_left and not any(miss.values()) and not patching: print("ALL DONE: go on with final.sh")
