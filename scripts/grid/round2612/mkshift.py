import json,sys,os,datetime as D
from collections import defaultdict
src,inst,root=sys.argv[1:4]
Q=json.load(open(src))
def sh(t,s):
    t=t.rstrip('Z'); t=t if '.' in t else t+'.'; t=t.ljust(29,'0')
    b=D.datetime.strptime(t[:26],'%Y-%m-%dT%H:%M:%S.%f')+D.timedelta(seconds=s); return b.strftime('%Y-%m-%dT%H:%M:%S.%f')+t[26:29]+'Z'
for k in range(-6,7):
    days=defaultdict(list)
    for x in Q:
        y=dict(x); y['start']=sh(x['start'],k+float(sys.argv[4])); y['stop']=sh(x['stop'],k+float(sys.argv[4])); days[y['start'][:10]].append(y)
    for d,v in days.items():
        p=f'{root}/s{k}/data/{inst}/{d[:4]}/{d[5:7]}'; os.makedirs(p,exist_ok=True); json.dump(v,open(f"{p}/{d.replace('-','')}_signals.json",'w'))
