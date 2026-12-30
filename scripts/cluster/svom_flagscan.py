"""FLAG values, equal time stamps within one GRD, and pile-up on whole seconds, per hour file; the same around catalogue events.
Rule tested for GECAM: >= 3 events of one detector on one time stamp cannot be real (dead time 4 us).
usage: flagscan.py <shard> <shards>; reads flag_hours.txt, flag_cat.csv; writes flag/h_<shard>.csv and flag/c_<shard>.csv"""
import csv,sys,glob,os,datetime as dt,collections,json,numpy as np
from astropy.io import fits
A="/gecamfs/SVOM/Archived-DATA/GRM-DATA/L1B/daily"; E0=dt.datetime(2017,1,1); w,ws=map(int,sys.argv[1:3])
FMT={"D":">f8","E":">f4","I":">i2","B":"u1"}
def met(s):
    a,_,f=s.rstrip("Z").partition("."); return (dt.datetime.strptime(a,"%Y-%m-%dT%H:%M:%S")-E0).total_seconds()+(float("0."+f) if f else 0)
def runs(t):
    if not len(t): return np.zeros(0,int),t
    e=np.r_[0,np.flatnonzero(np.diff(t))+1,len(t)]; return np.diff(e),t[e[:-1]]
C=collections.defaultdict(list)
for r in csv.DictReader(open("flag_cat.csv")): C[r["start"][:10],int(r["start"][11:13])].append((r["start"],met(r["start"]),met(r["stop"])))
K=[l.split() for l in open("flag_hours.txt")][w::ws]
HD="day hour sets file n_versions size_ratio n gti_s flags flags_in_gti flags_kept runs2 runs3_9 runs10_99 runs100 max_run max_run_kept run3_whole_second whole_second_events near20us near20us_expected max_whole_second max_reversal big_reversals rev_flags rev_whole".split()
FO=open(f"flag/h_{w}.csv","w"); FC=open(f"flag/c_{w}.csv","w"); o=csv.writer(FO); o.writerow(HD); c=csv.writer(FC)
c.writerow("start count_win max_run_win max_run_2s flags_win flags_2s n_2s whole_second_events_2s max_whole_second_2s n_kept_win".split())
for q,h,sets in K:
    h=int(h); d=dt.date.fromisoformat(q); F=sorted(glob.glob(f"{A}/{d:%Y/%m/%d}/grm_evt/svom_grm_evt_{d:%y%m%d}_{h:02d}_v*.fits")); f=F[-1]
    X=[]; J=collections.Counter(); JG=collections.Counter(); JK=collections.Counter(); a=dict.fromkeys(HD,0); RF=collections.Counter()
    try:
        with fits.open(f,memmap=True) as H:
            G=[(float(x[0]),float(x[1])) for x in H["GTI"].data]
            for k in (1,2,3):
                u=H[f"EVENTS0{k}"]; D=np.dtype([(y.name,FMT[y.format[-1]]) for y in u.columns]); assert D.itemsize==u.header["NAXIS1"]
                with open(f,"rb") as g: g.seek(u.fileinfo()["datLoc"]); v=np.fromfile(g,dtype=D,count=u.header["NAXIS2"])
                t=v["TIME"].astype(float); fl=v["FLAG"]; r=np.diff(t); a["n"]+=len(t)
                if len(r):
                    a["max_reversal"]=max(a["max_reversal"],float(-r.min())); b=np.flatnonzero(r<-1e-3); a["big_reversals"]+=len(b); RF.update(map(int,fl[b+1][:100000])); a["rev_whole"]+=int((t[b+1]%1==0).sum())
                keep=(v["EVT_TYPE"]==0)&(v["ANTI_COIN"]==0)&(v["PI"]>=25)&(v["PI"]<256); ing=np.zeros(len(t),bool)
                for x,y in G: ing|=(t>=x)&(t<=y)
                for n,m in ((J,slice(None)),(JG,ing),(JK,ing&keep)): n.update({i:int(z) for i,z in enumerate(np.bincount(fl[m],minlength=1)) if z})
                s=np.argsort(t,kind="stable"); t=t[s]; fl=fl[s]; keep=(keep&ing)[s]; L,T=runs(t); Lk,_=runs(t[keep])
                a["runs2"]+=int((L==2).sum()); a["runs3_9"]+=int(((L>2)&(L<10)).sum()); a["runs10_99"]+=int(((L>9)&(L<100)).sum()); a["runs100"]+=int((L>99).sum())
                a["max_run"]=max(a["max_run"],int(L.max(initial=0))); a["max_run_kept"]=max(a["max_run_kept"],int(Lk.max(initial=0)))
                W=T%1==0; a["run3_whole_second"]+=int((W&(L>2)).sum()); a["whole_second_events"]+=int(L[W].sum()); a["max_whole_second"]=max(a["max_whole_second"],int(L[W].max(initial=0)))
                a["near20us"]+=int(((t%1)<2e-5).sum()); a["near20us_expected"]+=len(t)*2e-5
                X.append((t,fl,keep))
        a["gti_s"]=round(sum(min(y,1e12)-x for x,y in G),1); a["flags"],a["flags_in_gti"],a["flags_kept"]=[json.dumps(dict(sorted(z.items()))) for z in (J,JG,JK)]
        a["rev_flags"]=json.dumps(dict(sorted(RF.items()))); a["near20us_expected"]=round(a["near20us_expected"],1)
        for st,s,e in C.get((q,h),[]):
            M=[0,0,0,0]; f1=collections.Counter(); f2=collections.Counter(); n2=nk=nw=ws2=mw=0; m1=m2=0
            for t,fl,kp in X:
                i,j=np.searchsorted(t,s-1e-7),np.searchsorted(t,e+1e-7); p,z=np.searchsorted(t,np.floor(s-2)),np.searchsorted(t,np.ceil(s+2)+1e-9)
                m1=max(m1,int(runs(t[i:j])[0].max(initial=0))); L,T=runs(t[p:z]); m2=max(m2,int(L.max(initial=0))); f1.update(map(int,fl[i:j])); f2.update({y:int(x) for y,x in enumerate(np.bincount(fl[p:z],minlength=1)) if x})
                n2+=z-p; nw+=j-i; nk+=int(kp[i:j].sum()); W=T%1==0; ws2+=int(L[W].sum()); mw=max(mw,int(L[W].max(initial=0)))
            c.writerow([st,nw,m1,m2,json.dumps(dict(f1)),json.dumps(dict(f2)),n2,ws2,mw,nk])
    except Exception as x: a["flags"]="ERR "+repr(x)[:120]
    a.update(day=q,hour=h,sets=sets,file=os.path.basename(f),n_versions=len(F),size_ratio=round(os.path.getsize(f)/max(map(os.path.getsize,F)),4))
    o.writerow([a[k] for k in HD]); FO.flush(); FC.flush()
print("END",w,len(K))
