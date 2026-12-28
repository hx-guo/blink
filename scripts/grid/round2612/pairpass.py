"""per-pass 04-03B lag in quiet seconds, integer-second shifts -2..2"""
import sys; sys.argv=[sys.argv[0],'GRID-03B',sys.argv[1],sys.argv[2],'x']+sys.argv[1:]
import numpy as np
src=open('survey.py').read().split("days = sorted(")[0]; exec(src)
import glob
days=sorted(x[-10:] for x in glob.glob(f"{G}/GRID-03B/fits7/20??/??/??")); days=[d for d in days if vfiles('GRID-04','fits7',d)][part::parts]
def quiet(t):
    s=t>>22; s0=s[0]; n=np.bincount(s-s0); return t[(n<1500)[s-s0]]
for day in days:
    P4=[]
    for f in vfiles('GRID-04','fits7',day):
        try: g=load(f); P4.append((g[0],g[1],quiet(g[2]),os.path.basename(f)))
        except Exception: pass
    for f in vfiles('GRID-03B','fits7',day):
        try: gs,ge,t,_=load(f)
        except Exception: continue
        if len(t)<1000: continue
        u,c=np.unique(quiet(t),return_counts=True); cl=u[c>=3]
        for a,b,t4,n4 in P4:
            lo,hi=max(gs,a)+3,min(ge,b)-3
            if hi-lo<60: continue
            c0=cl[(cl>lo*2**22)&(cl<hi*2**22)]; r=[]
            for k in range(-2,3):
                x=c0+k*2**22; i0=np.searchsorted(t4,x+1934-168); i1=np.searchsorted(t4,x+1934+168); r.append(int((i1-i0).sum()))
            print('P',day,os.path.basename(f),len(c0),*r,flush=True)
print('DONE',len(days))
