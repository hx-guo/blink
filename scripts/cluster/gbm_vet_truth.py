"""False kills and purity of the vet checks overflow_pair and data_gap over 2012-11..2020-12.

Truth: official TGF catalogue, on-board TGF triggers, WWLLN association; purity from the association rates per
duration of the catalogue period (above 1 after 2016 only says that WWLLN sees more strokes than it did then).
Run in a directory with d/ww_truth.csv, d/ww_ext.csv, d/ana/*.csv, d/ext_all.csv.

Usage: gbm_vet_truth.py <vet_flat.csv: start,fa,z,grb,det_share,pair_n,pair_flag,gap_ms,gap_flag>
"""
import csv,sys,numpy as np
from scipy.stats import beta
rd=lambda *P:{r['start']:r for p in P for r in csv.DictReader(open(p))}
W=rd('d/ww_truth.csv');W.update({k:v for k,v in rd('d/ww_ext.csv').items()});O=rd('d/ana/truth_trig.csv');V=rd(sys.argv[1]);F=rd('d/ana/feat2_truth.csv','d/ext_all.csv')
from gbm_trig_match import load_triggers
tt=np.array(sorted(t for t,typ,n in load_triggers('d/ana/fermigtrig.txt') if typ=='TGF'))
S=sorted(s for s in V if s in F); print(len(V),len(S))
pm=np.array([float(F[s]['peak_met']) for s in S]); fa=np.array([float(V[s]['fa']) for s in S])
trig=np.array([np.any((pm[i]>=tt-.017)&(pm[i]<=tt+.001)) for i in range(len(S))])
as_=np.array([W[s]['assoc']=='1' for s in S]); ch=np.array([(int(W[s]['assoc_p300'])+int(W[s]['assoc_m300']))/2 for s in S])
cat=np.array([O.get(s,{}).get('in_cat')=='1' for s in S]); early=np.array([s<'2016-08' for s in S])
pair=np.array([V[s]['pair_flag']=='True' for s in S]); gap=np.array([V[s].get('gap_flag')=='True' for s in S]); bad=np.array([V[s]['grb']=='True' or W[s]['is_train']=='1' for s in S])
up=lambda k,n: beta.ppf(.95,k+1,n-k)
for nm,X in (('pair',pair),('gap',gap)):
    print('==',nm,'flagged',X.sum(),'fa<=1e-5',(X&(fa<=1e-5)).sum(),'associated among flagged',as_[X].sum(),'expected',round(as_[~X].mean()*X.sum(),1))
    for tn,t in (('official catalogue',cat),('associated',as_),('trigger',trig),('any truth',cat|as_|trig)):
        k,n=(X&t).sum(),t.sum(); print('  false kill',tn,k,'/',n,'95%% upper %.2f%%'%(100*up(k,n)))
E=[50,100,200,400]; R=np.array([.658,.526,.370,.160,.043]); b=np.digitize([float(F[s]['bin_us']) for s in S],E)
for per,pp in (('2012-11..2016-07',early),('2016-08..2020-12',~early)):
  for v,k in (('none',~bad),('pair',~bad&~pair),('pair+gap',~bad&~pair&~gap)):
    for x in (1e-5,1e-4,1e-3):
        m=k&pp&(fa<=x); vv=(as_-ch)[m]/R[b[m]]; rng=np.random.default_rng(0)
        print(per,v,x,'N',m.sum(),'assoc',as_[m].sum(),'purity %.3f +- %.3f'%(vv.mean(),vv.std()/m.sum()**.5),'in cat',(m&cat).sum() if per[3]=='2' else '')
