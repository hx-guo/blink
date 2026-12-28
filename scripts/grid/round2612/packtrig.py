# python3 packtrig.py SAT FROM TO OUTDIR : one niced process; per day keeps only candidate neighbourhoods, plus the exposure summary of every pass
import sys,os,re,numpy as np,warnings; warnings.filterwarnings('ignore')
from astropy.io import fits
import trig
s,a,b,out=sys.argv[1:5]; p=f'/data/GRID/data/GRID-{s}/pipeline/'; os.makedirs(out,exist_ok=True); ev={};po={}
for f,dic in (('latest_evt.csv',ev),('latest_posatt.csv',po)):
    for l in open(p+f).read().split():
        m=re.search(r'_(\d{12})_(\d{12})_',l)
        if m and a<=m.group(1)[:8]<=b: dic[m.group(0)]=l
days=sorted({k[1:9] for k in ev}); days=[d for i in range(8) for d in days[[0,4,2,6,1,5,3,7][i]::8]]   # evenly thinned order
X=open(f'{out}/exposure.csv','a')   # day,pass,live_s,searchable_s,clean seconds in |mlat|<33 proxies: |lat| bins, usable detectors
for day in days:
    o=f'{out}/{day}.npz'
    if os.path.exists(o): continue
    R={};names=[];n=0
    for k in sorted(x for x in ev if x[1:9]==day):
        try:
            h=fits.open(p+ev[k],memmap=False); g=h['GTI'].data; em=np.asarray(h['EBOUNDS'].data['E_MIN'],float); T=[];D=[];P=[];Y=[]
            for i in range(4):
                d=h[f'EVENTS{i}'].data; T.append(np.round(np.asarray(d['TIME'],float)*2**22).astype(np.int64)); D.append(np.full(len(d),i,np.uint8)); P.append(np.asarray(d['PI']).astype(np.int16)); Y.append(np.asarray(d['EVT_TYPE']).astype(np.uint8))
            t,d,q,y=map(np.concatenate,(T,D,P,Y)); j=np.argsort(t,kind='stable'); t,d,q,y=t[j],d[j],q[j],y[j]
            if len(t)<10: continue
        except Exception as e: print(k,'ERR',e,flush=True); continue
        s0=int(g['START'].min()); sec=(t>>22)-s0; ok=sec>=0; t,d,q,y,sec=t[ok],d[ok],q[ok],y[ok],sec[ok]
        if len(t)<10: continue
        rate=np.bincount(sec); hot=rate>3000; z=None; npos=0
        try:
            z=fits.open(p+po[k],memmap=False)[1].data; tz=np.asarray(z['TIME'],float); hot|=np.interp(np.arange(len(rate))+s0+.5,tz,np.nan_to_num(np.asarray(z['MCILWAIN_L'],float),nan=99.))>=3
            npos=int(np.isfinite(np.asarray(z['Latitude'],float)).sum())
        except Exception as e: print(k,'POS',e,flush=True)
        ch=np.r_[0,np.cumsum(np.diff(t)>4)]; bits=np.zeros(ch[-1]+1,np.uint8); np.bitwise_or.at(bits,ch,(1<<d).astype(np.uint8)); multi=(bits&(bits-1))[ch]>0
        E=np.where((q>=1)&(q<=len(em)),em[np.clip(q-1,0,len(em)-1)],0); adm=(y==1)&(q>=1)&(q<len(em))&(E>=30)
        good=~hot&(rate>0); nd=len(set(d[adm].tolist())); X.write(f"{day},{k},{int((rate>0).sum())},{int(good.sum())},{nd},{npos},{float(np.median(rate[good])) if good.any() else 0:.0f}\n")
        keep=(multi|adm)&~hot[sec]; t,d,q,y,adm,ch=t[keep],d[keep],q[keep],y[keep],adm[keep],ch[keep]
        m=trig.mask(t,ch,adm,d) if len(t) else np.zeros(0,bool)
        if not m.any(): continue
        tt=t[m]; R[f't{n}']=np.diff(tt,prepend=tt[0]); R[f't0{n}']=tt[0]; R[f'dt{n}']=d[m]|(y[m]<<2); R[f'pi{n}']=q[m].astype(np.uint8); R[f'rate{n}']=rate.astype(np.uint32); R[f'hot{n}']=hot
        R[f'gti{n}']=np.array([g['START'].min(),g['STOP'].max()]); R[f'emin{n}']=em.astype(np.float32)
        if z is not None: R[f'pos{n}']=np.stack([np.asarray(z[c],float) for c in ('TIME','Longitude','Latitude','Altitude','POS_TYPE','SAA','MCILWAIN_L')],1)[::10]
        names.append(f'{n} {ev[k]}'); n+=1
    X.flush(); R['names']=np.array(names); np.savez_compressed(o+'.tmp.npz',**R); os.rename(o+'.tmp.npz',o); print(day,len(names),os.path.getsize(o)//1000,flush=True)
print('DONE',flush=True)
