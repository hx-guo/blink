"""Events at a fixed phase of the second in GECAM-C hours. usage: py.sh lock.py <day> <hour> <phase0> <phase1> [second of a candidate]"""
import sys, collections, datetime as dt, numpy as np
from gev import find, tables, ladder, cut, EPOCH
day,hr,p0,p1=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]); h=dt.datetime.strptime(day+hr,"%Y-%m-%d%H"); f=find("c","g",h); lo,n,emin,_=ladder(f); H=(h-EPOCH["c"]).total_seconds(); print(day,hr,f.split("/")[-1])
K=collections.defaultdict(list); S=0
for det,tab in tables(f):
    if tab is None: continue
    q=np.array(tab[:]) if len(tab)<4e6 else np.array(tab[len(tab)//2-2000000:len(tab)//2+2000000]); t=q["TIME"].astype(float); ph=t%1; m=(ph>=p0)&(ph<p1); w=p1-p0; r=((ph>=.3)&(ph<.6)); sec=len(np.unique(np.floor(t)))
    ex=m.sum()/w/sec; ba=r.sum()/.3/sec; pi=q["PI"].astype(int); e=emin[np.clip(pi,0,len(emin)-1)]
    B=[0,20,40,80,150,300,1e5]; hi=np.histogram(e[m],B)[0]/w/sec; hb=np.histogram(e[r],B)[0]/.3/sec
    c=np.bincount((np.floor(t[m])-np.floor(t.min())).astype(int)); fine=np.histogram(ph,np.arange(p0-.001,p1+.0011,.0001))[0]
    print("det %2d s %d rate at phase %.0f elsewhere %.0f | <20,40,80,150,300,> keV at %s else %s | max in one second %d mean %.2f | types %s gain0 %.2f"%(det,sec,ex,ba,hi.round().astype(int).tolist(),hb.round().astype(int).tolist(),c.max() if len(c) else 0,m.sum()/sec,dict(zip(*map(np.ndarray.tolist,np.unique(q["EVT_TYPE"][m],return_counts=True)))),(q["GAIN_TYPE"][m]==0).mean()))
    if det in (1,4,8,11): print("     0.1 ms bins from %.4f:"%(p0-.001),fine.tolist())
