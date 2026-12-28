import numpy as np,glob,re,datetime as D
tot=hot=zero=nm=lo=0;files=0
for f in sorted(glob.glob('pack11B/*.npz')):
    z=np.load(f)
    for s in z['names']:
        n,name=s.split(' ',1); r=z['rate'+n];h=z['hot'+n]; files+=1; tot+=len(r); zero+=(r==0).sum(); hot+=(h&(r>0)).sum()
        q=re.findall(r'\d{12}|\d{10}',name); 
        if len(q)>=2:
            fm='%Y%m%d%H%M' if len(q[0])==12 else '%y%m%d%H%M'; nm+=(D.datetime.strptime(q[1],fm)-D.datetime.strptime(q[0],fm)).total_seconds()
print('files',files,'name h %.1f span h %.1f zero-rate h %.1f hot h %.1f clean h %.1f'%(nm/3600,tot/3600,zero/3600,hot/3600,(tot-zero-hot)/3600))
