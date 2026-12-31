"""Did the runs of run_check and run_rerun really search? Per listed hour: status, searched seconds and candidates against the state before."""
import collections, csv, glob, json, sys, tarfile
T = "/scratchfs2/gecam/guohx/team2610/gecam/run_v4/"; P = {(r["inst"], r["day"].replace("-", ""), r["hour"]): r for r in csv.DictReader(open("ana/pile0.csv"))}
for b in sys.argv[1:]:
    n = collections.Counter(); bad = []; t = tarfile.open(b); M = {m.name.strip("./"): m for m in t.getmembers()}; first = 1
    for k in sorted(M):
        if not k.endswith("/hours.txt"): continue
        i, d, _ = k.split("/"); H = t.extractfile(M[k]).read().decode().strip().split(","); j = json.load(t.extractfile(M["%s/%s/%s_hours.json" % (i, d, d)])); tm = t.extractfile(M["%s/%s/time.txt" % (i, d)]).read().decode().strip()
        if first: print({x: (y if x != "hours" else y[:1]) for x, y in j.items()}); first = 0
        S = {"%02d" % u["hour"]: u for u in j["hours"]}
        for h in H:
            u = S.get(h, {}); s = u.get("status"); p = P.get((i, d, h)); n[i, s, u.get("reason")] += 1
            if s != "searched" or tm.startswith("0.0"): bad.append((i, d, h, s, u.get("reason"), tm[:22], p and (p["file"], p["n_events"], p["gti_s"])))
    print(b, dict(n)); print("not searched or instant", len(bad)); [print(" ", *x) for x in bad[:40]]
