"""Entry list for svom_extended_emission.py: v9a pool with fa <= 20, trains, anything near a GRM on-board or
GBM GRB/SGR trigger, and the triggers themselves. Also writes grm_triggers.txt. gbmtrig.txt: name MET type reliability."""
import json,csv,datetime as dt,glob,os,bisect,collections
E0=dt.datetime(2017,1,1)
B="/scratchfs2/gecam/guohx/round2612/svom/"
def met(s):
    w,_,f=s.rstrip("Z").partition("."); return (dt.datetime.strptime(w,"%Y-%m-%dT%H:%M:%S")-E0).total_seconds()+(float("0."+f) if f else 0)
fm=[]
for d in glob.glob("/gecamfs/SVOM/Archived-DATA/GRM-DATA/L2/triggers/20*/*/tn*"):
    n=os.path.basename(d); fm.append(((dt.datetime.strptime(n[2:15],"%y%m%d_%H%M%S")-E0).total_seconds(),n[-2:],n))
fm.sort(); open(B+"grm_triggers.txt","w").write("".join("%.0f %s %s\n"%x for x in fm))
print("GRM triggers",collections.Counter(x[1] for x in fm),fm[0],fm[-1])
print(collections.Counter(x[2][2:6] for x in fm if x[1]=="fm"))
gbm=[l.split() for l in open(B+"gbmtrig.txt")]; gbm=[(float(g[1]),g[2],g[0]) for g in gbm]
lo,hi=met("2024-06-25T00:00:00"),met("2026-12-28T00:00:00")
ref=sorted([t for t,k,n in fm if k=="fm"]+[t for t,k,n in gbm if k in("GRB","SGR")])
def near(t):
    i=bisect.bisect_left(ref,t-11); return i<len(ref) and ref[i]<=t+2
pool=json.load(open("/scratchfs2/gecam/guohx/team2610/svom/tgfs_svom_v9a.json"))
w=csv.writer(open(B+"list.csv","w")); w.writerow("tag,start,stop,delay,bin,count".split(",")); C=collections.Counter()
for x in pool:
    s=x["signal"]; fa=s["false_positive_per_year"]
    if fa<=20 or x["train"]["is_train"] or near(met(s["start"])):
        w.writerow(["C",s["start"],s["stop"],s["delay"],s["bin_size_best"],s["count"]]); C["C"]+=1
for t,k,n in gbm:
    if k in("GRB","SGR") and lo<=t<=hi: w.writerow(["T_"+k,"%.6f"%t,"%.6f"%(t+1e-3),"","",""]); C[k]+=1
for t,k,n in fm:
    if k=="fm": w.writerow(["T_FM","%.6f"%t,"%.6f"%(t+1e-3),"","",""]); C["FM"]+=1
print(C)
