import numpy as np,glob,os,trig
os.makedirs('packF',exist_ok=True)
for f in sorted(glob.glob('pack11B/*.npz')):
    z=np.load(f); R={};names=[]
    for s in z['names']:
        n=s.split(' ',1)[0]; t=int(z['t0'+n])+np.cumsum(z['t'+n].astype(np.int64)); dt=z['dt'+n]; em=z['emin'+n]; q=z['pi'+n].astype(int)
        if len(t)<8: continue
        ch=np.r_[0,np.cumsum(np.diff(t)>4)]; adm=((dt>>2)==1)&(q>=1)&(q<len(em)); adm&=em[np.clip(q-1,0,len(em)-1)]>=30
        k=trig.mask(t,ch,adm,(dt&3).astype(np.uint8))
        if not k.any(): continue
        tt=t[k]; R['t'+n]=np.diff(tt,prepend=tt[0]); R['t0'+n]=tt[0]; R['dt'+n]=dt[k]; R['pi'+n]=z['pi'+n][k]
        for c in('rate','hot','gti','emin','pos'):
            if c+n in z.files: R[c+n]=z[c+n]
        names.append(s)
    if names: R['names']=np.array(names); np.savez_compressed('packF/'+os.path.basename(f),**R)
