import numpy as np,csv,glob,datetime as D
exec(open('cov2.py').read().split("z=np.load('cov11")[0])
c=list(csv.DictReader(open('/root/guohx/ihep/data/hxmt-v9/catalog_v9.csv'))); K=c[0].keys(); la=[k for k in K if 'lat' in k.lower()][0]; lo=[k for k in K if 'lon' in k.lower()][0]; st=[k for k in K if 'start' in k.lower() or 'time' in k.lower()][0]; print(la,lo,st,len(c))
hla=np.array([float(x[la]) for x in c]); hlo=(np.array([float(x[lo]) for x in c])+180)%360-180
ut=np.array([int(x[st][11:13])+int(x[st][14:16])/60 for x in c]); lst=(ut+hlo/15)%24
# HXMT exposure density per unit area at latitude phi: 1/sqrt(sin^2 i - sin^2 phi)
inc=np.radians(43); expo=1/np.sqrt(np.maximum(np.sin(inc)**2-np.sin(np.radians(hla))**2,.02))
R=600.; X=lambda a,o: np.stack([np.cos(np.radians(a))*np.cos(np.radians(o)),np.cos(np.radians(a))*np.sin(np.radians(o)),np.sin(np.radians(a))],1)
hx=X(hla,hlo)
def dens(lat,lon,t):
    l=((t%86400)/3600+lon/15)%24; n=np.abs((l-22.4+12)%24-12)<6; out=np.zeros(len(lat)); x=X(lat,lon)
    hn=np.abs((lst-22.4+12)%24-12)<2; hd=np.abs((lst-10.4+12)%24-12)<2
    for i in range(0,len(lat),20000):
        d=(x[i:i+20000]@hx.T)>np.cos(R/6371); out[i:i+20000]=np.where(n[i:i+20000],(d*(hn/expo)).sum(1),(d*(hd/expo)).sum(1))
    return out
s=slice(None,None,6)
y3=(dens(lat[ok][s],lon[ok][s],met[ok][s])*live[ok][s]).sum()*6; h3=live[ok].sum()
z=np.load('cov11.npz'); g=slice(None,None,60); y11=dens(z['A'][g],z['O'][g],z['T'][g]).sum()*60; h11=len(z['T'])
print('expected yield per clean hour, 11B/03B = %.2f'%((y11/h11)/(y3/h3)))
