"""Keep only the neighbourhoods (+-15 s) of candidate bursts from a pass.
A window of k admitted counts (chains on three or more detectors counted once) is kept when its Poisson probability is below 1e-7,
two orders of magnitude looser than the search threshold (20 per year on 1 ms)."""
import numpy as np
from math import lgamma,log
KS=(8,10,12,16,24,32,48,64)
def logsf(k,mu):            # upper bound of ln P(N>=k), mu<k
    mu=np.maximum(mu,1e-12); r=np.minimum(mu/(k+1),0.95); return k*np.log(mu)-mu-lgamma(k+1)-np.log1p(-r)
def hits(t,rate_ps):        # t ticks (sorted, chains collapsed); rate_ps: rate at each event
    h=[]
    for k in KS:
        if len(t)<k: break
        dt=(t[k-1:]-t[:len(t)-k+1])/2**22; m=dt<=1.0e-3; mu=rate_ps[:len(dt)]*np.maximum(dt,2e-6)
        i=np.where(m&(mu<k))[0]
        if len(i): h.append(t[i][logsf(k,mu[i])<log(1e-7)])
    return np.sort(np.concatenate(h)) if h else np.array([],np.int64)
def mask(t,chain,adm,det,pad=15):
    """t: all kept triggers; chain: chain id per trigger; adm: admitted; chains on >=3 detectors count once, pairs count as two"""
    a=np.where(adm)[0]
    if len(a)<8: return np.zeros(len(t),bool)
    c0=chain-chain[0]; bits=np.zeros(c0[-1]+1,np.uint8); np.bitwise_or.at(bits,c0,(1<<det).astype(np.uint8)); n=(bits&1)+(bits>>1&1)+(bits>>2&1)+(bits>>3&1)
    u=a[np.r_[True,np.diff(chain[a])>0]|(n[c0[a]]<3)]; tu=t[u]; s=(tu-tu[0])>>22; c=np.bincount(s); r=np.maximum(c[s],20).astype(float)
    # the smaller of this second and its neighbours, so a burst or an edge does not raise its own background
    p=np.pad(c,1,mode='edge'); r=np.maximum(np.minimum(r,np.minimum(p[:-2],p[2:])[s]),20.)
    h=hits(tu,r); 
    if not len(h): return np.zeros(len(t),bool)
    lo=np.searchsorted(t,h-pad*2**22); hi=np.searchsorted(t,h+pad*2**22); d=np.zeros(len(t)+1,int); np.add.at(d,lo,1); np.add.at(d,hi,-1); return np.cumsum(d[:-1])>0
