"""Burst rule on SVOM: null from random live times, false kills on WWLLN-confirmed TGFs, removal on triggers."""
import csv,glob,json,bisect,numpy as np,datetime as dt,collections
B="/scratchfs2/gecam/guohx/round2612/svom/"; E0=dt.datetime(2017,1,1)
def met(s):
    if "T" not in s: return float(s)
    w,_,f=s.rstrip("Z").partition("."); return (dt.datetime.strptime(w,"%Y-%m-%dT%H:%M:%S")-E0).total_seconds()+(float("0."+f) if f else 0)
R=[]
for f in sorted(glob.glob(B+"ee/ee_*.csv")): R+=list(csv.DictReader(open(f)))
fl=lambda x: float(x) if x not in("",None) else np.nan
for r in R:
    r["t"]=met(r["start"])
    for k in("z","e1","e2","e3","obs","exp","count","n_best","dur_ms","pi50","pi25","pi75","rate","peak_n","peak_lp"): r[k]=fl(r[k])
    ex=np.array([r["e1"],r["e2"],r["e3"]]); r["share"]=ex.max()/max(ex.sum(),1) if ex[0]==ex[0] else np.nan
print("rows",collections.Counter(r["tag"] for r in R)," no data",collections.Counter(r["tag"] for r in R if r["obs"]!=r["obs"]))
C=[r for r in R if r["tag"]=="C"]; ok=[r for r in C if r["obs"]==r["obs"]]
print("reconcile n_best==count: %d/%d"%(sum(r["n_best"]==r["count"] for r in ok),len(ok)))
mm=collections.Counter(r["start"][:7] for r in ok if r["n_best"]!=r["count"]); print("mismatch months",sorted(mm.items()))
pool={x["signal"]["start"]:x for x in json.load(open("/scratchfs2/gecam/guohx/team2610/svom/tgfs_svom_v9a.json"))}
fm=sorted(float(l.split()[0]) for l in open(B+"grm_triggers.txt") if " fm " in l)
g=[l.split() for l in open(B+"gbmtrig.txt")]; gg=sorted(float(x[1]) for x in g if x[2]=="GRB"); gs=sorted(float(x[1]) for x in g if x[2]=="SGR")
def near(a,t,pad): 
    i=bisect.bisect_left(a,t-10-pad); return i<len(a) and a[i]<=t+2
for r in ok:
    x=pool[r["start"]]; r["fa"]=x["signal"]["false_positive_per_year"]; r["assoc"]=bool(x["lightning"]["associated"]); r["cov"]=bool(x["lightning"]["in_coverage"]); r["train"]=x["train"]["is_train"]
    r["lab"]="".join(["F" if near(fm,r["t"],1) else "","G" if near(gg,r["t"],0) else "","S" if near(gs,r["t"],0) else ""]); r["lat"]=x["signal"]["position"]["latitude"]
Z=np.array([r["z"] for r in R if r["tag"]=="RANDOM"]); n=np.isfinite(Z)
print("RANDOM N",len(Z),"noZ",(~n).sum(),"mean %.3f sd %.3f"%(Z[n].mean(),Z[n].std()),{k:int((Z[n]>k).sum()) for k in(3,4,5,6,8)})
rr=[r for r in R if r["tag"]=="RANDOM" and r["z"]>5]; print(" Z>5 random: share<0.6:",sum(r["share"]<.6 for r in rr)); 
for r in sorted(rr,key=lambda r:-r["z"])[:12]: print("   %.0f z=%.1f share=%.2f rate=%.0f"%(r["t"],r["z"],r["share"],r["rate"]))
def show(name,S):
    z=np.array([r["z"] for r in S]); print("%-46s N=%5d noZ=%d Z>3 %d Z>4 %d Z>5 %d (share<.6 %d) maxZ %.2f"%(name,len(S),np.isnan(z).sum(),(z>3).sum(),(z>4).sum(),(z>5).sum(),sum(r["z"]>5 and r["share"]<.6 for r in S),np.nanmax(z) if len(S) else np.nan))
nt=[r for r in ok if not r["train"]]
show("assoc fa<=1e-5",[r for r in nt if r["assoc"] and r["fa"]<=1e-5]); show("assoc fa<=1e-3",[r for r in nt if r["assoc"] and r["fa"]<=1e-3]); show("assoc fa<=20",[r for r in nt if r["assoc"] and r["fa"]<=20])
show("no trigger, not assoc, fa<=1e-5",[r for r in nt if not r["assoc"] and not r["lab"] and r["fa"]<=1e-5]); show("no trigger, not assoc, 1e-5..1e-3",[r for r in nt if not r["assoc"] and not r["lab"] and 1e-5<r["fa"]<=1e-3]); show("no trigger 1e-3..20",[r for r in nt if not r["lab"] and 1e-3<r["fa"]<=20])
show("trigger GBM GRB, any fa",[r for r in nt if "G" in r["lab"]]); show("trigger SGR, any fa",[r for r in nt if "S" in r["lab"]]); show("trigger FM only, any fa",[r for r in nt if r["lab"]=="F"]); show("train",[r for r in ok if r["train"]])
print("--- fa<=1e-3 or (fa<=20 & assoc): any trigger label or Z>4")
sel=sorted([r for r in nt if (r["fa"]<=1e-3 or (r["fa"]<=20 and r["assoc"]))],key=lambda r:r["t"]); print("D pre-veto",len(sel))
for r in sel:
    if r["lab"] or r["z"]>4 or r["z"]!=r["z"]: print("  %s fa=%.1e n=%d z=%6.2f share=%.2f dur=%.2fms pi50=%.0f assoc=%d lat=%.1f lab=%s rate=%.0f"%(r["start"],r["fa"],r["count"],r["z"],r["share"],r["dur_ms"],r["pi50"],r["assoc"],r["lat"],r["lab"],r["rate"]))
for tag in("T_GRB","T_SGR","T_FM"):
    S=[r for r in R if r["tag"]==tag and r["obs"]==r["obs"]]
    for lp in(-1,-4,-7,-10):
        q=[r for r in S if r["peak_lp"]<=lp]; print(tag,"data",len(S),"brightest-1ms log10p<=%d: %d, Z>5 %d, Z>5&share<.6 %d, Z>4 %d"%(lp,len(q),sum(r["z"]>5 for r in q),sum(r["z"]>5 and r["share"]<.6 for r in q),sum(r["z"]>4 for r in q)))
    if tag!="T_FM":
        for r in S:
            if r["peak_lp"]<=-10: print("    %s %.0f n=%d lp=%.0f z=%.1f share=%.2f pi50=%.0f"%(tag,r["t"],r["peak_n"],r["peak_lp"],r["z"],r["share"],r["pi50"]))
a=np.array([r["pi50"] for r in nt if r["assoc"] and r["fa"]<=1e-3]); print("assoc pi50 pct",np.percentile(a,[0,1,5,50,95]))
