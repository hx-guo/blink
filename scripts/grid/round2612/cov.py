import numpy as np,glob
def summ(tag,t,lat,lon,w):
    lst=((t%86400)/3600+lon/15)%24; night=(lst>18)|(lst<4); w=w/3600
    lon=(lon+180)%360-180; land=((lon>-90)&(lon<-40))|((lon>5)&(lon<40))|((lon>90)&(lon<155))
    tr=abs(lat)<25; print(tag,'clean h %.0f; |lat|<25: %.0f (%.0f%%); night %.0f, day %.0f; tropics night in the three thunderstorm longitude bands %.0f'%(w.sum(),w[tr].sum(),100*w[tr].sum()/w.sum(),w[tr&night].sum(),w[tr&~night].sum(),w[tr&night&land].sum()), 'night LST med %.1f'%np.median(lst[tr&night]))
T=[];A=[];O=[]
for f in sorted(glob.glob('pack11B/*.npz')):
    z=np.load(f)
    for s in z['names']:
        n=s.split(' ')[0]; 
        if 'pos'+n not in z.files: continue
        p=z['pos'+n]; r=z['rate'+n]; g=~z['hot'+n]&(r>0); s0=np.floor(z['gti'+n][0]); ts=s0+np.arange(len(r))[g]+.5; o=np.isfinite(p[:,2])
        if o.sum()<2: continue
        lo=np.rad2deg(np.unwrap(np.deg2rad(p[o,1]))); T.append(ts);A.append(np.interp(ts,p[o,0],p[o,2]));O.append(np.interp(ts,p[o,0],lo))
T,A,O=map(np.concatenate,(T,A,O)); summ('11B 2024',T,A,O,np.ones(len(T)))
import json; np.savez('cov11.npz',T=T,A=A,O=O)
