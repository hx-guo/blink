"""Is the difference between the two hours.json of B 2021-01-20 only the dropped events? usage: py.sh gate.py [old.json new.json]
PASS needs, for every hour: same status, searched seconds, coverage and candidate number; the only new metrics are the three *_without_time; every other
metric equal, except n_events, which may be lower by exactly events_without_time, and events_outside_gti / merged_gain_duplicates, which are printed.
On PASS the three rerun jobs are put in front of todo.txt, once."""
import json, os, sys
a, b = (json.load(open(p)) for p in (sys.argv[1:3] or ("ana/val9/b20210120_w8.json", "ana/val9/b20210120_w9.json")))
NEW = {"events_without_time", "gti_seconds_without_time", "cpd_events_without_time"}; bad = []; n = 0
if {k: v for k, v in a.items() if k != "hours"} != {k: v for k, v in b.items() if k != "hours"}: bad.append("day level fields differ")
if len(a["hours"]) != len(b["hours"]): bad.append("number of hours")
for x, y in zip(a["hours"], b["hours"]):
    if x == y: continue
    n += 1; m, k = x.get("metrics") or {}, y.get("metrics") or {}; print("hour", x["hour"], {q: (m.get(q), k.get(q)) for q in sorted(set(m) | set(k)) if m.get(q) != k.get(q)}, "candidates", x["n_signals"], y["n_signals"], "searched", x["searched_seconds"], y["searched_seconds"])
    if {q: v for q, v in x.items() if q != "metrics"} != {q: v for q, v in y.items() if q != "metrics"}: bad.append((x["hour"], "not only metrics"))
    lost = k.get("events_without_time", 0)
    if m["n_events"] - k["n_events"] != lost: bad.append((x["hour"], "n_events", m["n_events"] - k["n_events"], lost))
    if not lost and not k.get("cpd_events_without_time", 0): bad.append((x["hour"], "differs without lost events"))
    for q in set(m) | set(k):
        if m.get(q) != k.get(q) and q not in NEW | {"n_events", "events_outside_gti", "merged_gain_duplicates"}: bad.append((x["hour"], q))
if not n: bad.append("no difference at all this time")
print("GATE", "FAIL" if bad else "PASS", bad)
if not bad and len(sys.argv) == 1 and not os.path.exists("rerun_queued"):
    R = os.getcwd() + "/"; old = open("todo.txt").read()
    open("todo.txt", "w").write("".join("%d 1 rerun%d rerun_hours.sh %sbin/blink_w9 %srerun_%d.txt 0 1 r%d\n" % (mem, i, R, R, i, i) for i, mem in ((0, 41000), (1, 20000), (2, 20000))) + old); open("rerun_queued", "w").write("rerun_0..2 with blink_w9\n")
