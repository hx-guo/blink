import csv,gzip,numpy as np
from gev import *
import json, os
EVENTS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "events.json")))  # times are kept out of the code
ut=EVENTS["why3"]; u,f=split(ut); s0=u.hour*3600+u.minute*60+u.second+f
c=[]
for r in csv.DictReader(gzip.open("/scratchfs2/gecam/guohx/team2610/gecam/run_v4/gecam-b/2021/20210809_pool.csv.gz","rt")):
    a,g=split(r["start"]); x=a.hour*3600+a.minute*60+a.second+g+float(r["delay_us"])*1e-6-s0
    if abs(x)<30 and float(r["bin_us"])>=5: c.append((float(r["fa"]),round(x,4),r["bin_us"],r["count"],r["n_core_m150"]))
print(sorted(c)[:5])
ev=window("b",ut,-2,2); t=ev["t"]; n=np.searchsorted(t,t+5e-5)-np.arange(len(t)); 
for i in np.argsort(-n)[:4]: print(round(t[i]*1e3,3),"ms n(50us)",n[i])
