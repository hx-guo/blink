# pack passes for transfer: python3 pack.py SAT FROM TO OUTDIR   (dates YYYYMMDD, inclusive)
# kept: every event of a coincidence chain (gap <= 4 ticks, >= 2 detectors) + single events that the search admits (EVT_TYPE 1, E>=30 keV)
# seconds above 3000 c/s or at L>=3 are left out and leave a hole in seg
import sys,os,re,numpy as np
from astropy.io import fits
s,a,b,out=sys.argv[1:5]; p=f'/data/GRID/data/GRID-{s}/pipeline/'; os.makedirs(out,exist_ok=True)
ev={};po={}
for f,dic in (('latest_evt.csv',ev),('latest_posatt.csv',po)):
    for l in open(p+f).read().split():
        m=re.search(r'_(\d{12})_(\d{12})_',l)
        if m and a<=m.group(1)[:8]<=b: dic[m.group(0)]=l
days=sorted({k[1:9] for k in ev})
for day in days:
    o=f'{out}/{day}.npz'
    if os.path.exists(o): continue
    R={}; names=[]
    for n,k in enumerate(sorted(x for x in ev if x[1:9]==day)):
        try:
            h=fits.open(p+ev[k],memmap=False); g=h['GTI'].data; em=np.asarray(h['EBOUNDS'].data['E_MIN'],float)
            T=[];D=[];P=[];Y=[]
            for i in range(4):
                d=h[f'EVENTS{i}'].data; T.append(np.round(np.asarray(d['TIME'],float)*2**22).astype(np.int64)); D.append(np.full(len(d),i,np.uint8)); P.append(np.asarray(d['PI']).astype(np.int16)); Y.append(np.asarray(d['EVT_TYPE']).astype(np.uint8))
            t,d,q,y=map(np.concatenate,(T,D,P,Y)); j=np.argsort(t,kind='stable'); t,d,q,y=t[j],d[j],q[j],y[j]
            if len(t)<10: continue
        except Exception as e: print(k,'ERR',e,flush=True); continue
        # live segments: split where nothing was read for > 1 s, and where the rate exceeds 20 kc/s
        s0=int(g['START'].min()); sec=(t>>22)-s0; ok=sec>=0; t,d,q,y,sec=t[ok],d[ok],q[ok],y[ok],sec[ok]
        rate=np.bincount(sec); hot=rate>3000
        try:
            z=fits.open(p+po[k],memmap=False)[1].data; Ls=np.interp(np.arange(len(rate))+s0+.5,np.asarray(z['TIME'],float),np.nan_to_num(np.asarray(z['MCILWAIN_L'],float),nan=99.)); hot|=Ls>=3
        except Exception as e: print(k,'POS',e,flush=True); z=None
        gap=np.where(np.diff(t)>1<<22)[0]
        cut=np.concatenate([[0],gap+1,[len(t)]]); seg=np.array([[t[u],t[v-1]] for u,v in zip(cut[:-1],cut[1:]) if v-u>1],np.int64).reshape(-1,2)
        c=np.concatenate([[0],np.cumsum(np.diff(t)>4)]); bits=np.zeros(c[-1]+1,np.uint8); np.bitwise_or.at(bits,c,(1<<d).astype(np.uint8))
        multi=(bits&(bits-1))[c]>0
        E=np.where((q>=1)&(q<=len(em)),em[np.clip(q-1,0,len(em)-1)],0); adm=(y==1)&(q>=1)&(q<len(em))&(E>=30)
        keep=(multi|adm)&~hot[sec]
        tt=t[keep]; R[f't{n}']=np.diff(tt,prepend=t[0]).astype(np.uint32) if len(tt) and np.diff(tt,prepend=t[0]).max()<2**32 else np.diff(tt,prepend=t[0])
        R[f'dt{n}']=(d[keep]|(y[keep]<<2)); R[f'pi{n}']=q[keep].astype(np.uint8); R[f'seg{n}']=seg; R[f't0{n}']=np.int64(t[0]); R[f'sec0{n}']=np.int64(s0)
        R[f'rate{n}']=rate.astype(np.uint32); R[f'hot{n}']=hot; R[f'gti{n}']=np.array([g['START'].min(),g['STOP'].max()]); R[f'emin{n}']=em.astype(np.float32)
        R[f'ny{n}']=np.array([[((d==i)&(y==u)).sum() for u in range(4)] for i in range(4)])
        try:
            R[f'pos{n}']=np.stack([np.asarray(z[c],float) for c in ('TIME','Longitude','Latitude','Altitude','POS_TYPE','SAA','MCILWAIN_L')],1)[::10]
        except Exception as e: print(k,'POS',e,flush=True)
        names.append((n,ev[k]))
    R['names']=np.array([f'{n} {x}' for n,x in names]); np.savez_compressed(o+'.tmp.npz',**R); os.rename(o+'.tmp.npz',o); print(day,len(names),os.path.getsize(o)/1e6,flush=True)
print('DONE',flush=True)
