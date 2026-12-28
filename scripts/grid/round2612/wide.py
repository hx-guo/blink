import json,glob,collections
R=[]
for f in glob.glob('r1/data/*/*/*/*_signals.json')+glob.glob('f11/data/*/*/*/*_signals.json'):
    V={v['start']:v for v in json.load(open(f.replace('signals','vet')))} if glob.glob(f.replace('signals','vet')) else {}
    for s in json.load(open(f)): R.append((s,V.get(s['start'])))
print('days',len(glob.glob('r1/data/*/*/*/*_signals.json')),'cands',len(R)); C=collections.Counter()
for s,v in R:
    fa=s['false_positive_per_year']; C[s['instrument'],'<=1e-5' if fa<=1e-5 else '<=1' if fa<=1 else '>1', v and v['grb']['flagged']]+=1
for k,n in sorted(C.items(),key=str): print(k,n)
for s,v in sorted(R,key=lambda x:x[0]['start']):
    if s['false_positive_per_year']<=1e-5:
        p=s['position']; e=[x for x in v['light_curve']['events'] if -500<x['t_us']<1500] if v else []
        d=collections.Counter(x['det'] for x in v['light_curve']['events']) if v else {}
        print(s['instrument'][-3:],s['start'][:23],'%.0e'%s['false_positive_per_year'],s['count'],'bg/s %.0f'%(s['mean']/s['bin_size_best']),'%.0fus'%(s['bin_size_best']*1e6),'%.0f,%.0f'%(p['longitude'],p['latitude']),'share %.2f'%v['det_share_max'],'z',v['grb'].get('z') and round(v['grb']['z'],1),v['grb']['flagged'])
