import json,re,datetime as D,numpy as np
from astropy.io import fits
L={}
for q in json.load(open('d3.json')):
    s=q[0][-3:]; p=f'/data/GRID/data/GRID-{s}/pipeline/'
    if s not in L: L[s]=[(m.group(1),m.group(2),l) for l in open(p+'latest_evt.csv').read().split() for m in [re.search(r'_(\d{12})_(\d{12})_',l)] if m]
    t=(D.datetime.strptime(q[1][:26],'%Y-%m-%dT%H:%M:%S.%f')-D.datetime(2018,1,1)).total_seconds(); e=(D.datetime.strptime(q[2][:26],'%Y-%m-%dT%H:%M:%S.%f')-D.datetime(2018,1,1)).total_seconds(); k=q[1][:16].replace('-','').replace('T','').replace(':','')
    done=False
    for a,b,l in L[s]:
        if a[:8] not in (k[:8],) or not (int(a)-2<=int(k)<=int(b)+2): continue
        h=fits.open(p+l,memmap=False); T=[np.asarray(h[f'EVENTS{i}'].data['TIME'],float) for i in range(4)]
        if max(len(x) for x in T)==0 or not (min(x[0] for x in T if len(x))<t<max(x[-1] for x in T if len(x))): continue
        n=[int(((x>=t-3e-7)&(x<=e+3e-7)).sum()) for x in T]; w=[int(((x>=t-1e-4)&(x<=e+2e-4)).sum()) for x in T]; r=[round(((x>t-5)&(x<t+5)).sum()/10) for x in T]
        print(s,q[1][:23],'%.0e'%q[3],'%.0f'%q[5],'win us %.0f'%((e-t)*1e6),'in window by det',n,'-100..+200us',w,'rate',r); done=True; break
    if not done: print(s,q[1][:23],'file not found')
