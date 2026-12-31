"""Fix the state exact.sh works on: days of run_v4 plus the bundled days of run_w1, and the patch bundles present now. usage: exactdays.py <tag>"""
import glob, os, sys, tarfile
for s in "abc":
    d = {os.path.basename(p)[:8] for p in glob.glob("/scratchfs2/gecam/guohx/team2610/gecam/run_v4/gecam-%s/*/*_hours.json" % s)}; n = len(d)
    for p in glob.glob("run_w1/gecam-%s/bundle*.tar" % s):
        with tarfile.open(p) as t: d |= {m.split("/")[0] for m in t.getnames() if m.endswith("_hours.json")}
    open("ana/%s_days_%s.txt" % (sys.argv[1], s), "w").write("".join(x + "\n" for x in sorted(d))); print(s, "run_v4", n, "with run_w1", len(d))
open("ana/%s_bundles.txt" % sys.argv[1], "w").write("".join(p + "\n" for p in sorted(glob.glob("run_patch/bundle_*.tar") + glob.glob("run_rerun/bundle_*.tar") + glob.glob("run_check/bundle_*.tar"))))
