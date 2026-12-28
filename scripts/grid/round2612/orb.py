import numpy as np,glob,re,collections
from scipy.optimize import least_squares
p=np.load('pos03b.npy'); S={}
for f in glob.glob('sv/pp_*.txt'):
    for l in open(f):
        if l.startswith('P '):
            x=l.split(); c=np.array(x[4:],int); b=np.median(c); s=(c-b)/np.sqrt(b+1); j=int(np.argmax(c)); k=re.search(r'\d{10}_\d{10}',x[2]).group(0)
            if s[j]>6: S[int(k[:10])]=j-2
key=p[:,0].astype(int); t=p[:,2]; day=np.floor(t/86400)
gm=lambda t:np.deg2rad((280.46061837+360.98564736629*((t+6575*86400)/86400-0.5))%360)  # 2018-01-01 0h = J2000+6575 d (J2000 is noon)
la,lo=np.deg2rad(p[:,3]),np.deg2rad(p[:,4]); a=6378.137;e2=.00669438;h=p[:,5]; h=np.where(h>5000,h/1e3,h); N=a/np.sqrt(1-e2*np.sin(la)**2)
r=np.stack([(N+h)*np.cos(la)*np.cos(lo+gm(t)),(N+h)*np.cos(la)*np.sin(lo+gm(t)),(N*(1-e2)+h)*np.sin(la)],1); R=np.linalg.norm(r,axis=1); u=r/R[:,None]
print('radius',np.percentile(R,[1,50,99])); out=collections.defaultdict(list); rms=[]
for d in np.unique(day):
    m=(day>=d)&(day<d+1); ks=np.unique(key[m]); 
    if len(ks)<6: continue
    T=t[m]-t[m].mean(); U=u[m]; k=key[m]; w=np.sqrt(398600.4/np.median(R[m])**3); _,_,V=np.linalg.svd(U); n0=V[2]; n0*=np.sign(np.sum(n0*np.cross(U[:-1],U[1:]).sum(0))) or 1
    inc0=np.arccos(n0[2]); Om0=np.arctan2(n0[0],-n0[1])
    def th(q):
        Om=q[1]+q[2]*T/86400; ex=np.stack([np.cos(Om),np.sin(Om),0*Om],1); ey=np.stack([-np.sin(Om)*np.cos(q[0]),np.cos(Om)*np.cos(q[0]),0*Om+np.sin(q[0])],1); return np.arctan2((U*ey).sum(1),(U*ex).sum(1)),(U*np.stack([np.sin(Om)*np.sin(q[0]),-np.cos(Om)*np.sin(q[0]),0*Om+np.cos(q[0])],1)).sum(1)
    x,_=th([inc0,Om0,.0172]); g=np.arange(-6e-3,6e-3,2e-6); best=max(((abs(np.exp(1j*(x-(1+dw)*w*T)).mean()),dw) for dw in g))[1]; u0=np.angle(np.exp(1j*(x-(1+best)*w*T)).mean())
    def res(q):
        x,z=th(q); L=q[3]+(1+q[4]*1e-3)*w*T; dx=np.angle(np.exp(1j*(x-L-q[5]*np.sin(x)-q[6]*np.cos(x)-q[7]*np.sin(2*x)))); return np.r_[dx,z]*6900
    f=least_squares(res,[inc0,Om0,.0172,u0,best*1e3,0,0,0],loss='soft_l1',f_scale=2); e=res(f.x)[:m.sum()]; v=np.median(R[m])*w
    E={q:np.median(e[k==q]) for q in ks}; lab={q:S.get(q) for q in ks}; z=[E[q] for q in ks if lab[q]==0]
    if len(z)<2: continue
    b=np.median(z); rms.append(np.std(z)); 
    for q in ks:
        if lab[q] in(0,1): out[lab[q]].append((E[q]-b)/v)
print('days',len(rms),'median scatter of offset-0 passes km',np.median(rms))
for k,v in out.items(): v=np.array(v); print('offset',k,'n',len(v),'along-track residual s: median %.3f, 16-84 %.3f %.3f'%(np.median(v),*np.percentile(v,[16,84])))
