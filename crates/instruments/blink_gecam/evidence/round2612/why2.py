import glob,json
from gev import *
import json, os
EVENTS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "events.json")))  # times are kept out of the code
V="/scratchfs2/gecam/guohx/team2610/gecam/run_v4/gecam-b/"
for ut in EVENTS["why2"]:
    b,f=split(ut); m=(b-EPOCH["b"]).total_seconds()+f; p=find("b","g",b.replace(minute=0,second=0))
    h=json.load(open(V+"%s/%s_hours.json"%(ut[:4],ut[:10].replace("-",""))))["hours"][b.hour]
    print("==",ut,"searched_s",h["searched_seconds"],"n_events",h["metrics"]["n_events"], h["metrics"].get("n_posatt_samples"))
    for q in sorted(glob.glob(p[:-6]+"*")):
        with fits.open(q,memmap=True,lazy_load_hdus=True) as x:
            g=x["GTI"].data; print("  ",q[-28:],os.path.getsize(q)//10**6,"MB hdus",len(x),"GTI cols",x["GTI"].columns.names,[(round(float(a[0])-m,1),round(float(a[1])-m,1)) for a in g][:4])
    for det,t in list(tables(p))[:2]:
        T=np.asarray(t["TIME"][::max(len(t)//400000,1)],float)-m; i=np.argmax(T>0); k=np.argsort(np.diff(T))[-4:]
        print("   det",det,"first %.1f last %.1f"%(T[0],T[-1]),"gaps(start,len):",[(round(T[j],1),round(T[j+1]-T[j],1)) for j in sorted(k)])
    ev=window("b",ut,-.6,.6); print("   events within .6 s",len(ev["t"]))
