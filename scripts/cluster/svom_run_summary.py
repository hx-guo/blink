"""Summary of a full SVOM run: pool, burst rule, selection options, recovery of the v8 confirmed sample, monthly rates."""
import csv,json,bisect,collections,datetime as dt,numpy as np
B="/scratchfs2/gecam/guohx/round2612/svom/"; E0=dt.datetime(2017,1,1)
def met(s):
    w,_,f=s.rstrip("Z").partition("."); return (dt.datetime.strptime(w,"%Y-%m-%dT%H:%M:%S")-E0).total_seconds()+(float("0."+f) if f else 0)
def load(p):
    o=[]
    for x in json.load(open(p)):
        s,l,t=x["signal"],x["lightning"],x["train"]
        o.append(dict(start=s["start"],t=met(s["start"]),e=met(s["stop"]),fa=s["false_positive_per_year"],n=s["count"],dur=s["bin_size_best"]*1e3,assoc=bool(l["associated"]),cov=bool(l["in_coverage"]),pc=l.get("coincidence_probability") or 0.,train=bool(t["is_train"]),nb=t["neighbors_10min"],lat=s["position"]["latitude"],lon=s["position"]["longitude"]))
    return sorted(o,key=lambda r:r["t"])
P=load(B+"tgfs_v10.json"); V={r["start"]:r for r in csv.DictReader(open(B+"vet_v10.csv"))}; days=list(csv.DictReader(open(B+"days_v10.csv")))
for r in P: r["z"]=float(V[r["start"]]["z"] or "nan") if r["start"] in V else None
print("days",len(days),"hours searched",sum(int(d["hours_searched"]) for d in days),"unordered",sum(int(d["unordered"]) for d in days),"missing",sum(int(d["missing"]) for d in days),"other",sum(int(d["other"]) for d in days))
S=lambda k:sum(float(d[k]) for d in days)
print("GTI searched %.0f s = %.2f d; live %.0f s = %.2f d = %.4f yr; dropouts %.1f s; residual %.3f s; no ephemeris %.0f s (%.2f%%)"%(S("searched_s"),S("searched_s")/86400,S("live_s"),S("live_s")/86400,S("live_s")/86400/365.25,S("dropout_s"),S("searched_s")-S("live_s")-S("dropout_s"),S("noeph_s"),100*S("noeph_s")/S("live_s")))
print("max daily residual",max(abs(float(d["searched_s"])-float(d["live_s"])-float(d["dropout_s"])) for d in days))
print("pool",len(P),"train",sum(r["train"] for r in P),"vetted (fa<=20)",len(V),"noZ",sum(1 for v in V.values() if v["z"]==""))
Q=[r for r in P if not r["train"]]
flag=sorted(r["t"] for r in P if r["z"] is not None and r["z"]>5)
def burst(r):
    if r["z"] is not None and r["z"]>5: return "Z"
    i=bisect.bisect_left(flag,r["t"]-1); return "same" if i<len(flag) and flag[i]<r["t"]+1 else ""
for r in P: r["b"]=burst(r)
def opt(name,T,LC,veto):
    s=[r for r in Q if r["fa"]<=T or (r["fa"]<=LC and r["assoc"])]; k=[r for r in s if not(veto and r["b"])]
    d=[r for r in k if r["fa"]<=T]; c=[r for r in d if r["cov"]]
    print("%-44s total %d = direct %d + lightning-only %d; removed %d (assoc %d); in coverage direct %d assoc %d = %.3f; chance rescues %.2f"%(name,len(k),len(d),len(k)-len(d),len(s)-len(k),sum(r["assoc"] for r in s if r not in k),len(c),sum(r["assoc"] for r in c),sum(r["assoc"] for r in c)/max(1,len(c)),sum(r["pc"] for r in Q if r["cov"] and T<r["fa"]<=LC)))
    return k,[r for r in s if r not in k]
opt("A fa<=1e-5, no lightning, Z",1e-5,0,True); opt("B 1e-5 + assoc<=1",1e-5,1,False); opt("B+Z",1e-5,1,True); opt("C0 1e-3, no lightning, Z",1e-3,0,True); opt("C 1e-3 + assoc<=1",1e-3,1,False); opt("C+Z",1e-3,1,True)
k,x=opt("D 1e-3 + assoc<=20 + Z",1e-3,20,True); opt("D without Z",1e-3,20,False)
for r in x: print("   removed",r["start"],"fa=%.1e z=%s %s assoc=%d"%(r["fa"],r["z"],r["b"],r["assoc"]))
print("   kept with Z>3:",[(r["start"],r["fa"],r["z"],r["assoc"]) for r in k if r["z"] is not None and r["z"]>3]); print("   kept without Z:",[r["start"] for r in k if r["z"] is None or r["z"]!=r["z"]])
a=[r["z"] for r in Q if r["assoc"] and r["fa"]<=20 and r["z"]==r["z"]]; print("associated fa<=20: N",len(a),"max Z %.2f"%max(a))
for lo,hi in((0,1e-8),(1e-8,1e-5),(1e-5,1e-3),(1e-3,1e-2),(1e-2,.1),(.1,1),(1,20),(20,700)):
    s=[r for r in Q if r["cov"] and lo<r["fa"]<=hi and not r["b"]]; print("   shell (%g,%g] N=%d assoc=%d %.3f chance %.2f"%(lo,hi,len(s),sum(r["assoc"] for r in s),sum(r["assoc"] for r in s)/max(1,len(s)),sum(r["pc"] for r in s)))
T=[r["t"] for r in P]
def match(r): 
    i=bisect.bisect_left(T,r["t"]-.05); c=[]
    while i<len(P) and P[i]["t"]<=r["e"]+1e-4:
        if P[i]["e"]>=r["t"]-1e-4: c.append(P[i])
        i+=1
    return min(c,key=lambda q:q["fa"]) if c else None
v8=[r for r in load("/scratchfs2/gecam/guohx/team2610/svom/scripts/tgfs_svom_v8.json")]; 
c8=[r for r in v8 if not r["train"] and r["assoc"] and r["fa"]<=1e-5]; m=[(r,match(r)) for r in c8]
print("v8 confirmed",len(c8),"found",sum(q is not None for _,q in m),"fa<=1e-3",sum(q is not None and q["fa"]<=1e-3 for _,q in m),"<=1e-5",sum(q is not None and q["fa"]<=1e-5 for _,q in m),"still assoc",sum(q is not None and q["assoc"] for _,q in m),"burst-flagged",sum(q is not None and q["b"]!="" for _,q in m)); print("   lost/weak",[(r["start"],r["fa"],q and q["fa"]) for r,q in m if q is None or q["fa"]>1e-3])
cat=[r for r in v8 if not r["train"] and (r["fa"]<=1e-5 or (r["fa"]<=1 and r["assoc"]))]; m=[(r,match(r)) for r in cat]; ks={q["start"] for q in k}
print("v8 catalogue",len(cat),"found",sum(q is not None for _,q in m),"in D+Z",sum(q is not None and q["start"] in ks for _,q in m)); print("   not in D+Z:",collections.Counter("no match" if q is None else "burst" if q["b"] else "fa" for _,q in m if q is None or q["start"] not in ks))
v9={r["start"]:r for r in load("/scratchfs2/gecam/guohx/team2610/svom/tgfs_svom_v9a.json")}; re=set(l.strip() for l in open(B+"days_re.txt")); nd=set(l.strip() for l in open(B+"days_new.txt"))
for nm,f in(("not reprocessed",lambda d:d not in re and d not in nd),("reprocessed",lambda d:d in re)):
    a={s for s in v9 if f(s[:10])}; b={r["start"] for r in P if f(r["start"][:10])}; print(nm,"v9a",len(a),"v10",len(b),"same start",len(a&b),"| fa<=1e-3:",sum(v9[s]["fa"]<=1e-3 for s in a),sum(r["fa"]<=1e-3 for r in P if f(r["start"][:10])),"identical fa",sum(v9[r["start"]]["fa"]==r["fa"] for r in P if r["start"] in a))
n=[r for r in P if r["start"][:10] in nd]; print("new days",len(nd),"pool",len(n),"fa<=1e-5",sum(r["fa"]<=1e-5 for r in n),"fa<=1e-3",sum(r["fa"]<=1e-3 for r in n),"burst-flagged at 1e-3",sum(r["fa"]<=1e-3 and r["b"]!="" for r in n))
mo=collections.defaultdict(float)
for d in days: mo[d["day"][:4]+"-"+d["day"][4:6]]+=float(d["live_s"])/86400
for q in sorted(mo):
    s=[r for r in k if r["start"][:7]==q and r["fa"]<=1e-3]; print("  ",q,"live %.2f d, D+Z direct %d, %.2f/d; pool %.0f/d"%(mo[q],len(s),len(s)/max(mo[q],1e-9),sum(r["start"][:7]==q for r in P)/max(mo[q],1e-9)))
csv.writer(open(B+"catalog_v10_D.csv","w")).writerows([["start","fa","count","bin_ms","layer","associated","in_coverage","lon","lat","grb_z"]]+[[r["start"],"%.6g"%r["fa"],r["n"],"%.4f"%r["dur"],"direct" if r["fa"]<=1e-3 else "lightning_only",int(r["assoc"]),int(r["cov"]),"%.4f"%r["lon"],"%.4f"%r["lat"],r["z"]] for r in k])
