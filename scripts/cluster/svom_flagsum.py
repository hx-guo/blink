"""Summary of flagscan.py. Refuses to report when an hour of the list is missing."""
import csv,glob,json,collections
H=list({(r["day"],int(r["hour"])):r for f in sorted(glob.glob("flag/h_*.csv")) for r in csv.DictReader(open(f)) if r.get("rev_whole") not in (None,"")}.values()); C={r["start"]:r for f in sorted(glob.glob("flag/c_*.csv")) for r in csv.DictReader(open(f))}
L={tuple(l.split()[:2]) for l in open("flag_hours.txt")}; got={(r["day"],r["hour"]) for r in H}; print("hours",len(H),"of",len(L),"missing",len(L-got)); assert L==got
E=[r for r in H if r["flags"].startswith("ERR")]; print("read errors",len(E),[(r["file"],r["flags"][:80]) for r in E[:5]]); H=[r for r in H if r not in E]
f=lambda r,k:float(r[k] or 0)
def tot(R,k):
    c=collections.Counter()
    for r in R: c.update({int(a):b for a,b in json.loads(r[k]).items()})
    n=sum(c.values()); return {a:"%d (%.4f%%)"%(b,100*b/n) for a,b in sorted(c.items())}
for nm in ("all","sample","cat","highrate","unordered"):
    R=[r for r in H if nm=="all" or nm in r["sets"].split("+")]
    print("==",nm,"hours",len(R),"events %.4g"%sum(f(r,"n") for r in R)); 
    for k in ("flags","flags_in_gti","flags_kept"): print("   ",k,tot(R,k))
    print("    runs 2/3-9/10-99/100+",[int(sum(f(r,k) for r in R)) for k in ("runs2","runs3_9","runs10_99","runs100")],"max run",max(f(r,"max_run") for r in R),"kept",max(f(r,"max_run_kept") for r in R),"runs>=3 on whole second",sum(f(r,"run3_whole_second") for r in R))
    print("    exact whole-second events",sum(f(r,"whole_second_events") for r in R),"max on one",max(f(r,"max_whole_second") for r in R),"| first 20 us of a second: %.0f expected %.0f"%(sum(f(r,"near20us") for r in R),sum(f(r,"near20us_expected") for r in R)))
    print("    hours with flag 1:",sum('"1"' in r["flags"] for r in R),"hours with reversals>1ms",sum(f(r,"big_reversals")>0 for r in R),"reversals landing on a whole second",sum(f(r,"rev_whole") for r in R),"max reversal s %.3f"%max(f(r,"max_reversal") for r in R))
print("largest runs",sorted(((int(f(r,"max_run")),r["file"],r["sets"],int(f(r,"runs3_9")),int(f(r,"run3_whole_second"))) for r in H),reverse=True)[:8])
print("highest event rates",[(r["file"][13:22],round(f(r,"n")/max(f(r,"gti_s"),1)),int(f(r,"max_run"))) for r in sorted(H,key=lambda r:-f(r,"n")/max(f(r,"gti_s"),1))[:6]])
print("newest version smaller than 99% of the largest:",[(r["file"],r["n_versions"],r["size_ratio"],r["sets"]) for r in H if f(r,"size_ratio")<.99][:20],sum(f(r,"size_ratio")<.99 for r in H))
for nm in ("rt","off"):
    K=[r["start"] for r in csv.DictReader(open(f"flag/{nm}.csv"))]; R=[C[k] for k in K if k in C]; q=[int(r["count"]) for r in csv.DictReader(open(f"flag/{nm}.csv"))]
    print("== catalogue",nm,len(K),"checked",len(R),"| max run in window",collections.Counter(int(r["max_run_win"]) for r in R),"in +-2 s",collections.Counter(int(r["max_run_2s"]) for r in R),"| max on one whole second +-2 s",collections.Counter(int(r["max_whole_second_2s"]) for r in R))
    print("   window flags",sum((collections.Counter({int(a):b for a,b in json.loads(r["flags_win"]).items()}) for r in R),collections.Counter()),"+-2 s flags",sum((collections.Counter({int(a):b for a,b in json.loads(r["flags_2s"]).items()}) for r in R),collections.Counter()))
    print("   kept count == search count",sum(int(C[k]["n_kept_win"])==n for k,n in zip(K,q) if k in C),"of",len(R)); print("   flag 1 near:",[(k,json.loads(C[k]["flags_win"]),json.loads(C[k]["flags_2s"])) for k in K if k in C and '"1"' in C[k]["flags_2s"]][:12])
    print("   runs>=3 near:",[(k,C[k]["max_run_win"],C[k]["max_run_2s"]) for k in K if k in C and int(C[k]["max_run_2s"])>2])
