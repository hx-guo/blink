"""Hours of the rerun lists that an ended job did not reach (it takes no new day after 20 h): new list and a line for todo.txt, once per job.
usage: rerun_left.py ; run by tendwatch.sh. A day that failed is reported and not tried again."""
import glob, os, tarfile
R = os.getcwd() + "/"; J = {"rerun0": ("rerun_0.txt", "r0"), "gaprun0": ("gaprun_0.txt", "g0"), "gaprun1": ("gaprun_1.txt", "g1"), "cpdrerun": ("cpdver_0.txt", "v0")}
for f in glob.glob("left_*.txt"): t = f[5:-4]; J["rerun_" + t] = (f, t)
for log, (lst, tag) in sorted(J.items()):
    p = "logs/%s.out" % log
    if not os.path.exists(p) or os.path.exists("left.%s.seen" % tag): continue
    L = open(p).read().splitlines()
    if not L or L[-1] != "patch %s end" % tag: continue
    have = {}   # day -> hours done, in any bundle: a list can be shared out over several jobs
    for b in glob.glob("run_rerun/bundle_*.tar"):
        with tarfile.open(b) as t:
            for m in t.getmembers():
                if m.name.endswith("/hours.txt"): have.setdefault(tuple(m.name.strip("./").split("/")[:2]), set()).update(t.extractfile(m).read().decode().strip().split(","))
    for t2 in {t for _, t in J.values()} - {tag}:   # days on the list of another job that has not ended: that job does them
        q = [(l, g) for l, g in J.values() if g == t2][0][0]; o = [k for k, v in J.items() if v[1] == t2][0]; o = "logs/%s.out" % o
        if t2.startswith(tag) and not (os.path.exists(o) and open(o).read().rstrip().endswith("patch %s end" % t2)):
            for l in open(q): have.setdefault((l.split()[0], l.split()[1].replace("-", "")), set()).update(l.split()[2].split(","))
    bad = {tuple(l.split()[:2]) for l in L if " FAILED " in l}; rest = [l for l in open(lst) if not set(l.split()[2].split(",")) <= have.get((l.split()[0], l.split()[1].replace("-", "")), set()) and tuple(l.split()[:2]) not in bad]
    print(log, "ended: days done", len(open(lst).readlines()) - len(rest), "failed", sorted(bad), "left", len(rest))
    if rest:
        n = tag + "x"; open("left_%s.txt" % n, "w").writelines(rest)
        with open("todo.txt", "a") as o: o.write("41000 1 rerun_%s rerun_hours.sh %sbin/blink_w9 %sleft_%s.txt 0 1 %s\n" % (n, R, R, n, n))
    open("left.%s.seen" % tag, "w").close()
