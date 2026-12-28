import json,csv,datetime as D,collections
cls={(q['start'][:19]):q['class_m2'] for q in csv.DictReader(open('/root/guohx/ihep/blink-wt/grid/crates/instruments/blink_grid/evidence/v19-classes/grid_mask_v19.csv')) if q['sat']=='GRID-03B'}
for t in ('03b','11b'):
    print('==',t)
    for k in range(-6,7):
        a=json.load(open(f'sh{t}/t_{k}.json')); c=collections.Counter(); ex=0; exA=0; l=[]
        for x in a:
            s=x['signal']; b=D.datetime.strptime(s['start'][:26],'%Y-%m-%dT%H:%M:%S.%f')-D.timedelta(seconds=k,microseconds=461 if t=='03b' else 0); g=cls.get(b.strftime('%Y-%m-%dT%H:%M:%S'),'sub') if t=='03b' else 'x'
            fa=s['false_positive_per_year']; g=g if g!='sub' else ('sub<=1' if fa<=1 else 'pool')
            p=x['lightning'].get('coincidence_probability') or 0; ex+=p; exA+=p if g=='A' else 0
            if x['lightning']['associated']: c[g]+=1; l.append((b.isoformat()[:23],g,'%.1e'%fa))
        print(k,dict(c),'chance all %.2f A %.3f'%(ex,exA), l if k else '')
