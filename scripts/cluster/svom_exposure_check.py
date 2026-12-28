"""Independent check of the exposure maps: GTI and orbit read with astropy, seconds binned at integer MET
seconds (not at the 1 s sample midpoints of the pipeline), local solar time from the mean Sun + equation of time."""
import sys,glob,tarfile,json,collections,datetime as dt,math,numpy as np
from astropy.io import fits
A="/gecamfs/SVOM/Archived-DATA/GRM-DATA/L1B/daily"; E0=dt.datetime(2017,1,1); B="/scratchfs2/gecam/guohx/round2612/svom/"
T={}
for f in glob.glob(B+"out_full*/w*.tar"):
    with tarfile.open(f) as t:
        for m in t:
            if m.name.endswith(("_exposure.json","_hours.json")) and any(d.replace("-","") in m.name for d in sys.argv[1:]): T[m.name.split("/")[-1]]=json.load(t.extractfile(m))
for d in sys.argv[1:]:
    D=dt.datetime.fromisoformat(d); k=d.replace("-","")
    if k+"_exposure.json" not in T: print(d,"not run yet"); continue
    e=T[k+"_exposure.json"]; H={r["hour"]:r for r in T[k+"_hours.json"]["hours"]}
    M=collections.Counter(); L=collections.Counter(); g=0.; miss=0
    for h in range(24):
        if H[h]["status"]!="searched": continue
        t=D+dt.timedelta(hours=h); s=(t-E0).total_seconds()
        o=fits.getdata(sorted(glob.glob(f"{A}/{D:%Y/%m/%d}/orb/svom_orb_{t:%y%m%d_%H}_v*"))[-1],"ORB")
        x=np.asarray(o["TIME"],float); lo=np.unwrap(np.radians(np.asarray(o["LON"],float))); la=np.asarray(o["LAT"],float)
        for a,b in fits.getdata(sorted(glob.glob(f"{A}/{D:%Y/%m/%d}/grm_evt/svom_grm_evt_{t:%y%m%d_%H}_v*"))[-1],"GTI"):
            a,b=max(a,s),min(b,s+3600)
            if b<=a: continue
            g+=b-a
            for q in np.arange(a,b,1.0):
                if q>x[-1]+1: miss+=1; continue
                P=math.degrees(np.interp(q,x,lo))%360; Q=np.interp(q,x,la); M[int(math.floor(Q+90)),int(P)]+=1
                w=2*math.pi*((E0+dt.timedelta(seconds=q)).timetuple().tm_yday-81)/364; eot=9.87*math.sin(2*w)-7.53*math.cos(w)-1.5*math.sin(w)
                L[int(math.floor(Q+90)),int(((q%86400)/3600+P/15+eot/60)%24*2)]+=1
    m={(i,j):c for i,j,c in e["map"]}; l={(i,j):c for i,j,c in e["lst"]}
    f=lambda a,b: sum(abs(a.get(k,0)-b.get(k,0)) for k in set(a)|set(b))/2
    la=lambda a: np.bincount([k[0] for k in a],weights=list(a.values()),minlength=180)
    print(d,"GTI %.0f live %.2f | no eph: ours %d theirs %.0f | cells %d vs %d, moved between cells: map %.0f s, lst %.0f s, by latitude %.0f s of %.0f"%(g,e["live_seconds"],miss,e["no_ephemeris_seconds"],len(M),len(m),f(M,m),f(L,l),abs(la(M)-la(m)).sum()/2,sum(m.values())),"lat range",min(k[0] for k in m)-90,max(k[0] for k in m)-89)
