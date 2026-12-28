import numpy as np,glob,collections
S={1:'03B',2:'03B',3:'03B',4:'03B',5:'03B',6:'03B',0:'03B',7:'04',8:'04',9:'04',10:'04',11:'07',12:'07',13:'02'}
R=collections.defaultdict(list);LG=[];bad=[]
for f in sorted(glob.glob('sv/survey_*.npz')):
    i=int(f.split('_')[1].split('.')[0]); z=np.load(f); R[S[i]].append(z['rows']); bad+=list(z['bad'])
    if S[i]=='03B': LG+=[(d,h,n) for d,h,n in zip(z['lagday'],z['lag'],z['ncl'])]
print('bad files',len(bad),bad[:5])
for s,x in R.items():
    r=np.concatenate(x); met,live,lon,lat,alt,L,rate,pul,npul,np2,n3,_=r.T; w=np.minimum(10,np.maximum(live,0)); full=live>9.5
    dur=np.where(True,10,10); cr=np.where(live>0.5,rate/np.maximum(live,.5),np.nan)
    p,l=np.radians(80.7),np.radians(-72.7); a,o=np.radians(lat),np.radians(lon); ml=np.degrees(np.arcsin(np.sin(a)*np.sin(p)+np.cos(a)*np.cos(p)*np.cos(o-l)))
    quiet=full&(np.abs(ml)<33); med=np.median(cr[quiet]); pos=np.isfinite(lat)
    H=lambda m: (live*m).sum()/3600
    nom=np.array(r[:,11]); 
    print(s,'live %.1f h  gap h %.2f'%(H(np.ones(len(r))), 0), 'pos frac %.3f'%(H(pos)/H(pos|~pos)),'quiet med %.0f'%med,'pulser h %.2f (%.2f%%) frac of seconds'%(pul.sum()/3600,100*pul.sum()/live.sum()))
    b1=(L>=3); b2=cr>10*med; belt=b1|b2
    print('   with position: L>=3 %.1f h, rate only %.1f h, clean %.1f h (|mlat|<33: %.1f); no position: rate>10x %.1f, rest %.1f'%(H(pos&b1),H(pos&~b1&b2),H(pos&~belt),H(pos&~belt&(np.abs(ml)<33)),H(~pos&b2),H(~pos&~b2)),' old cut 5000: >%.1f'%H(cr>5000))
    q=quiet&(pul>=9); o_=quiet&(pul==0); print('   quiet: pair rate pulser on %.2f/s off %.2f/s ; admitted rate on %.0f off %.0f; pulser clusters/s %.0f'%(np2[q].sum()/live[q].sum(),np2[o_].sum()/live[o_].sum(),np.median(cr[q]) if q.any() else 0,np.median(cr[o_]),npul[q].sum()/max(live[q].sum(),1)), 'pulser-on 10s bins',q.sum())
if LG:
    LG.sort(); e=np.arange(-995,1000,10); T=sum(h for _,h,_ in LG); 
    day=collections.defaultdict(list); 
    print('month  days ncl peak_us  excess')
    M=collections.defaultdict(lambda:[np.zeros(200),0,0])
    for d,h,n in LG:
        if n: M[d[:7]][0]+=h; M[d[:7]][1]+=n; M[d[:7]][2]+=1
    for m,(h,n,k) in sorted(M.items()):
        b=np.median(h); x=h-b; j=int(np.argmax(h)); w=slice(max(j-3,0),j+4); print(m,k,n,'peak %.1f'%((x[w]*e[w]).sum()/x[w].sum()),'height/b %.1f'%(h[j]/max(b,1)))
    pk=[]
    for d,h,n in LG:
        b=np.median(h); j=int(np.argmax(h)); 
        if n<300: continue
        ok=h[j]>b+8*np.sqrt(b+1); w=slice(max(j-3,0),j+4); x=h-b; pk.append((d,(x[w]*e[w]).sum()/x[w].sum() if ok else np.nan,n,h[j],b))
    v=np.array([x[1] for x in pk]); g=v[np.isfinite(v)]; print('days with >300 clusters',len(pk),'with peak',len(g),'med %.2f'%np.median(g),'std %.2f'%g.std(),'pct',np.percentile(g,[0,1,5,16,84,95,99,100]).round(1)); print('no peak:',[(x[0],int(x[2]),int(x[3]),x[4]) for x in pk if not np.isfinite(x[1])][:20]); print('outliers',[(x[0],round(x[1],1)) for x in pk if np.isfinite(x[1]) and abs(x[1]-np.median(g))>15][:20])
