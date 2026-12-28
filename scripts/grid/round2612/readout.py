import sys,os,numpy as np
from astropy.io import fits
R='/data/GRID/data'
N=int(sys.argv[1])
for s in sys.argv[2:]:
    p=f'{R}/GRID-{s}/pipeline'; L=[x for x in open(p+'/latest_evt.csv').read().split() if x.endswith('fits')]
    print('=====',s,len(L))
    for m in [L[int((i+.5)*len(L)/N)] for i in range(N)]:
        try: h=fits.open(p+'/'+m,memmap=False)
        except Exception as e: print(m,'ERR',e); continue
        g=h['GTI'].data; live=float((g['STOP']-g['START']).sum())
        T=[];D=[];ET={};rev=0;outg=0;emin=h['EBOUNDS'].data['E_MIN']
        for i in range(4):
            d=h[f'EVENTS{i}'].data; t=np.asarray(d['TIME'],float); rev+=int((np.diff(t)<0).sum())
            outg+=int(((t<g['START'].min())|(t>g['STOP'].max())).sum())
            for k,c in zip(*np.unique(d['EVT_TYPE'],return_counts=True)): ET[int(k)]=ET.get(int(k),0)+int(c)
            pi=np.asarray(d['PI']); ok=(pi>=1)&(pi<len(emin)); e=np.zeros(len(pi)); e[ok]=emin[pi[ok]-1]
            T.append(t);D.append(np.full(len(t),i))
        n=[len(t) for t in T]; t=np.concatenate(T); d=np.concatenate(D)
        if len(t)<500: print(m[-45:],'live %.0f n %s'%(live,n)); continue
        o=np.argsort(t,kind='stable'); t=t[o]; d=d[o]
        q=[]
        for k in range(18,31):
            x=t[:20000]*2.0**k; q.append(float(np.abs(x-np.round(x)).max()))
        k0=next((k for k,v in zip(range(18,31),q) if v<1e-3),None)
        us=np.round((t[:20000]-t[0])*1e7); usr=np.abs((t[:20000]-t[0])*1e7-us).max()
        sec=np.bincount((t-t[0]).astype(int)); medr=np.median(sec)
        # quiet part only: seconds near the median
        qs=np.abs(sec-medr)<0.3*medr; mask=qs[(t-t[0]).astype(int)]; 
        dt=np.diff(t); x=(d[1:]!=d[:-1])&mask[1:]&mask[:-1]; same=(~(d[1:]!=d[:-1]))&mask[1:]&mask[:-1]
        c=dt[x]; ss=dt[same]
        f=lambda a,b:float(((c>a)&(c<b)).mean())
        pdt=[np.diff(np.sort(T[i])) for i in range(4) if n[i]>100]
        # clusters
        cl=np.split(np.arange(len(t)),np.where(dt>0)[0]+1); sz=np.array([len(z) for z in cl]); 
        def trip(w): # >=3 distinct detectors within w
            j=np.searchsorted(t,t+w,side='right'); cnt=0; i=0
            idx=np.where(j-np.arange(len(t))>=3)[0]; last=-1
            for i in idx:
                if t[i]<=last: continue
                if len(set(d[i:j[i]]))>=3: cnt+=1; last=t[i]+w
            return cnt
        print(m.split('/')[-1],'live %.0f'%live,'n',n,'med/s %.0f'%medr,'max/s',sec.max(),'type',ET,'rev',rev,'out',outg,'2^k',k0,'res1e-7s %.2g'%usr)
        print('   emin %.0f..%.0f'%(emin[0],emin[-1]),'min dt/det us',['%.2f'%(z[z>0].min()*1e6) for z in pdt],'zero',[int((z==0).sum()) for z in pdt],'p0.1%%: %s'%['%.2f'%(np.quantile(z,1e-3)*1e6) for z in pdt])
        r=medr; print('   cross-det frac: 0:%.2e (0,1us):%.2e/%.2e (1,5):%.2e/%.2e (5,15):%.2e/%.2e (15,30):%.2e/%.2e (30,60):%.2e/%.2e'%((float((c==0).mean()),)+sum(((f(a,b),float(np.exp(-r*a)-np.exp(-r*b))) for a,b in ((0,1e-6),(1e-6,5e-6),(5e-6,15e-6),(15e-6,30e-6),(30e-6,60e-6))),())),
          'trip/s same-stamp %.3f <1us %.3f <5us %.3f'%(trip(0)/live,trip(1e-6)/live,trip(5e-6)/live),'longest gap ms %.1f'%(dt.max()*1e3),'n gaps rL>20: %d'%((dt*medr>20).sum()))
