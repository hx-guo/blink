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
    have = set(); b = "run_rerun/bundle_%s.tar" % tag
    if os.path.exists(b):
        with tarfile.open(b) as t: have = {tuple(m.strip("./").split("/")[:2]) for m in t.getnames() if m.endswith("/hours.txt")}
    bad = {tuple(l.split()[:2]) for l in L if " FAILED " in l}; rest = [l for l in open(lst) if (l.split()[0], l.split()[1].replace("-", "")) not in have and tuple(l.split()[:2]) not in bad]
    print(log, "ended: days done", len(have), "failed", sorted(bad), "left", len(rest))
    if rest:
        n = tag + "x"; open("left_%s.txt" % n, "w").writelines(rest)
        with open("todo.txt", "a") as o: o.write("41000 1 rerun_%s rerun_hours.sh %sbin/blink_w9 %sleft_%s.txt 0 1 %s\n" % (n, R, R, n, n))
    open("left.%s.seen" % tag, "w").close()
