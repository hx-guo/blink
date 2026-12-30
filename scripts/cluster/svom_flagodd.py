"""The odd hours of the scan in detail, short newest versions, and best-window counts of a catalogue sample."""
import csv,json,glob,os,datetime as dt,collections,sys,numpy as np
from astropy.io import fits
A="/gecamfs/SVOM/Archived-DATA/GRM-DATA/L1B/daily"; E0=dt.datetime(2017,1,1)
P=lambda d,h:sorted(glob.glob(f"{A}/{d:%Y/%m/%d}/grm_evt/svom_grm_evt_{d:%y%m%d}_{h:02d}_v*.fits"))
print("== newest version smaller than 99% of the largest, all days")
S=[(d.split(",")[0]) for d in open("days_v10.csv").read().split("\n")[1:] if d]; n=0
for s in S:
    d=dt.date(int(s[:4]),int(s[4:6]),int(s[6:])); D=collections.defaultdict(list)
    for f in sorted(glob.glob(f"{A}/{d:%Y/%m/%d}/grm_evt/*.fits")): D[os.path.basename(f).split("_")[4]].append(f)
    for h,F in D.items():
        z=[os.path.getsize(f) for f in F]; n+=1
        if z[-1]<.99*max(z): print("  ",s,h,"newest",os.path.basename(F[-1])[-8:-5],"%.3f of"%(z[-1]/max(z)),os.path.basename(F[int(np.argmax(z))])[-8:-5],[round(x/1e6) for x in z])
print("hours",n)
for d,h in ((dt.date(2025,9,20),9),(dt.date(2026,8,8),9),(dt.date(2026,1,4),22),(dt.date(2025,5,7),1)):
    for f in P(d,h)[-2:]:
        H=fits.open(f,memmap=True); s0=(dt.datetime.combine(d,dt.time(h))-E0).total_seconds(); print("==",os.path.basename(f),"GTI",[(round(a-s0,2),round(b-s0,2)) for a,b in H["GTI"].data][:5])
        for k in (1,2,3):
            v=H[f"EVENTS0{k}"].data; t=np.asarray(v["TIME"],float); fl=np.asarray(v["FLAG"]); r=np.diff(t); u,c=np.unique(t,return_counts=True); i=np.argsort(-c)[:3]
            print("  ",k,"n",len(t),"time rel. to hour min/median/max",[round(float(x)-s0,3) for x in (t.min(),np.median(t),t.max())] if len(t) else None,"most repeated",[(round(float(u[j])-s0,6),int(c[j]),collections.Counter(fl[t==u[j]].tolist())) for j in i],"runs>=3",int((c>2).sum()),"in s",sorted(set(np.floor(u[c>2]-s0).astype(int).tolist()))[:6],"outside hour+-4000 s",int(((t<s0-4400)|(t>s0+3700)).sum()),"reversals",[(round(float(t[j]-s0),3),round(float(t[j+1]-s0),3)) for j in np.flatnonzero(r<-1e-3)[:3]])
R={x["signal"]["start"]:x["signal"] for x in json.load(open("tgfs_v10.json"))}; K=[r["start"] for r in csv.DictReader(open("flag/rt.csv"))][::20]; ok=0; bad=[]
print("signal keys",sorted(next(iter(R.values()))))
def met(s):
    a,_,f=s.rstrip("Z").partition("."); return (dt.datetime.strptime(a,"%Y-%m-%dT%H:%M:%S")-E0).total_seconds()+float("0."+f)
for k in K:
    x=R[k]; s=met(k); d=dt.date.fromisoformat(k[:10]); T=[]
    with fits.open(P(d,int(k[11:13]))[-1],memmap=True) as H:
        for q in (1,2,3):
            v=H[f"EVENTS0{q}"].data; t=np.asarray(v["TIME"],float); i,j=np.searchsorted(t,[s-1,s+1]); w=v[i:j]; m=(w["EVT_TYPE"]==0)&(w["ANTI_COIN"]==0)&(w["PI"]>=25)&(w["PI"]<256); T.append(t[i:j][m])
    T=np.sort(np.concatenate(T)); e=met(x["stop"]); a=s+x["delay"]; c=int(((T>=a-2e-7)&(T<=a+x["bin_size_best"]+2e-7)).sum()); whole=int(((T>=s-2e-7)&(T<=e+2e-7)).sum())
    if c==x["count"]: ok+=1
    else: bad.append((k,x["count"],c,whole))
print("catalogue sample",len(K),"best-window count equal to the search",ok,"others",bad[:8])
