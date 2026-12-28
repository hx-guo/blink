"""Exposure residual of one hour: GTI, admitted-event gaps > 20 ms, each clipped to the hour or not."""
import sys,datetime as dt,numpy as np
sys.argv=[sys.argv[0]]+sys.argv[1:]
import types; ee=types.ModuleType("ee"); exec(open("ee.py").read().replace("\nmain()","\n"),ee.__dict__)
for q in sys.argv[1:]:
    h=int((dt.datetime.strptime(q,"%Y-%m-%dT%H")-ee.E0).total_seconds()//3600); r=ee.load(h)
    T,G,P,g=r; s=h*3600.; e=s+3600
    print(q,"file GTI rel. to hour:",[(round(a-s,3),round(b-s,3)) for a,b in g][:8],len(g))
    gaps=[]
    for a,b in g:
        x=T[(T>=a)&(T<=b)]; x=np.concatenate([[a],x,[b]]); d=np.diff(x)
        gaps+=[(x[i],x[i+1]) for i in np.where(d>.02)[0]]
    clip=lambda a,b:max(0,min(b,e)-max(a,s))
    print("  gaps",[(round(a-s,3),round(b-s,3)) for a,b in gaps][:8],"full %.3f clipped %.3f GTI clipped %.3f -> live %.3f"%(sum(b-a for a,b in gaps),sum(clip(*x) for x in gaps),sum(clip(*x) for x in g),sum(clip(*x) for x in g)-sum(clip(*x) for x in gaps)))
