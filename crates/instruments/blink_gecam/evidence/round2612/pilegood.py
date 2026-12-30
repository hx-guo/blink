import glob
from astropy.io import fits
import numpy as np
for f in ["/gecamfs/Archived-DATA/GSDC/LEVEL1/daily/2025/07/08/GECAM_B/GRD_evt/gbg_evt_250708_06_v00.fits"]+[x for x in glob.glob("/gecamfs/hebs/Archived-DATA/GSDC/LEVEL1/daily/2024/08/21/GRD_*/*_evt_240821_14*.fits")][:1]+[x for x in glob.glob("/gecamfs/hebs/Archived-DATA/GSDC/LEVEL1/daily/2023/08/16/GRD_*/*_evt_230816_17*.fits")][:1]:
    with fits.open(f,memmap=True) as H:
        ev=[x for x in H if x.name.startswith("EVENTS") and x.header["NAXIS2"]>100]; T=[]
        for x in ev:
            t=np.array(x.data["TIME"],float); e=np.r_[0,np.flatnonzero(np.diff(t))+1,len(t)]; L=np.diff(e); r=np.repeat(L,L); fl=np.array(x.data["FLAG"]); T.append((t,r>=3,(fl==2)|(fl==12)))
    o=int(min(t[0] for t,_,_ in T)); n=int(max(t[-1] for t,_,_ in T)-o)+2
    G=np.array([np.bincount((t[~p]-o).astype(int),minlength=n)[:n] for t,p,_ in T],float); P=np.array([np.bincount((t[p]-o).astype(int),minlength=n)[:n] for t,p,_ in T],float); Q=np.array([np.bincount((t[q&~p]-o).astype(int),minlength=n)[:n] for t,p,q in T],float)
    b=P>0; clean=(~b)&(G>0); R=[[],[],[]]
    for d,s in zip(*np.nonzero(b)):
        k=[i for i in range(max(0,s-15),min(n,s+16)) if clean[d,i]]
        if len(k)<4: continue
        m=np.median(G[d,k]); 
        for j,off in enumerate((-1,0,1)):
            if 0<=s+off<n and (off==0 or not b[d,s+off]) and G[d,s+off]>0: R[j].append(G[d,s+off]/m)
    print(f.split("/")[-1],"det-seconds with pile",int(b.sum()),"piled/good events per such second, median %.1f"%np.median(P[b]/np.maximum(G[b],1)),"zero good events in",int((G[b]==0).sum()))
    for j,off in enumerate((-1,0,1)):
        if R[j]: print("  good count in second T%+d / nearby pile-free median: n %d, percentiles 5 50 95"%(off,len(R[j])),np.round(np.percentile(R[j],[5,50,95]),2))
    w=np.flatnonzero(b.any(0)); print("  seconds",len(w),"from",w[0],"to",w[-1],"of",n,"; flagged with normal time in pile seconds",int(Q[:,b.any(0)].sum()),"elsewhere",int(Q[:,~b.any(0)].sum()))
