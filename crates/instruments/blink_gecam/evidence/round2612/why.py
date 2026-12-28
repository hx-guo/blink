import csv,gzip,json,numpy as np
from gev import *
import json, os
EVENTS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "events.json")))  # times are kept out of the code
V="/scratchfs2/gecam/guohx/team2610/gecam/run_v4/gecam-b/"
for ut in EVENTS["why"]:
    d=ut[:10].replace("-",""); u,f=split(ut); s0=u.hour*3600+u.minute*60+u.second+f; c=[]
    for r in csv.DictReader(gzip.open(V+"%s/%s_pool.csv.gz"%(d[:4],d),"rt")):
        a,g=split(r["start"]); x=a.hour*3600+a.minute*60+a.second+g-s0
        if abs(x)<1: c.append((abs(x),round(x*1e3,3),float(r["bin_us"]),r["count"],float(r["fa"])))
    h=json.load(open(V+"%s/%s_hours.json"%(d[:4],d)))["hours"][u.hour]
    print("==",ut,"cands within 1 s",len(c),[x[1:] for x in sorted(c)[:4]],{k:v for k,v in h["metrics"].items() if "drop" in k or "gain" in k or "gti" in k})
    ev=window("b",ut,-.6,.6); t=ev["t"]; hh,e=np.histogram(t,np.arange(-.6,.6001,.01)); print("  events per 10 ms (1.2 s):"," ".join(map(str,hh)))
    n=np.searchsorted(t,t+2e-4)-np.arange(len(t)); i=n.argmax(); print("  densest 200 us at %.3f ms: %d, detectors %s"%(t[i]*1e3,n[i],np.bincount(ev["det"][i:i+n[i]],minlength=26)[1:]))
    dt=np.diff(t); j=np.argsort(dt)[-3:]; print("  longest gaps ms",[(round(t[k]*1e3,2),round(dt[k]*1e3,2)) for k in j])
