"""gapscan.py against what the present reader reports for the same hours (run_patch, run_rerun). usage: py.sh gapval.py <gapscan csv>"""
import csv, glob, json, sys, tarfile
N = {}
for p in glob.glob("run_patch/bundle_*.tar") + glob.glob("run_rerun/bundle_*.tar"):
    if "smoke" in p: continue
    with tarfile.open(p) as t:
        for m in t.getnames():
            if m.endswith("_hours.json"):
                q = m.split("/"); d = q[-2]
                for h in json.load(t.extractfile(m))["hours"]:
                    if h["status"] == "searched": N[(q[-3], "%s-%s-%s" % (d[:4], d[4:6], d[6:]), "%02d" % h["hour"])] = h
def old(k):
    p = glob.glob("/scratchfs2/gecam/guohx/team2610/gecam/run_v4/%s/*/%s_hours.json" % (k[0], k[1].replace("-", "")))
    return next((h for h in json.load(open(p[0]))["hours"] if h["hour"] == int(k[2])), None) if p else None
n = bad = z = 0
for r in csv.DictReader(open(sys.argv[1])):
    k = (r["inst"], r["day"], r["hour"]); h = N.get(k)
    if not h or r["error"]: print("skip", k, r["error"]); continue
    e = h["metrics"].get("gti_seconds_without_events"); o = old(k); dif = o["searched_seconds"] - h["searched_seconds"] if o and o["status"] == "searched" else None; n += 1; z += e > 0
    ok = abs(e - float(r["empty_gti"])) < .01 and (dif is None or h["metrics"].get("gti_seconds_without_time") or abs(dif - float(r["empty_hour"])) < .01); bad += not ok
    if not ok: print(k, "reader cut", e, "gapscan", r["empty_gti"], "| searched old-new", dif, "gapscan", r["empty_hour"], "lost time s", h["metrics"].get("gti_seconds_without_time"), r["gaps"][:150])
print("hours", n, "with empty seconds", z, "disagree", bad)
