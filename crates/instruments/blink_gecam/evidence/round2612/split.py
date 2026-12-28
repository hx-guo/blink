"""Are S2/S3b thresholds, fitted on the published TGFs, stable out of sample? Fit on one random half, test on the other. Also the neighbours of the one TGF that S5 removes."""
import csv, gzip, numpy as np
from scipy.stats import binom, poisson
import json, os
EVENTS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "events.json")))  # times are kept out of the code
R=[]; nb=[]
for i in range(8):
    with gzip.open("ana/s1_b_%d_rows.csv.gz"%i,"rt") as f:
        for r in csv.DictReader(f):
            if r["tgf"]: R.append(r)
            if r["start"].startswith(EVENTS["burst_minute"]): nb.append(r)
best={}
for r in R:
    if float(r["log10_fa_m"])<=-3 and (r["tgf"] not in best or float(r["log10_fa_m"])<float(best[r["tgf"]]["log10_fa_m"])): best[r["tgf"]]=r
B=list(best.values()); n=len(B)
c=np.array([float(r["cpd_core"]) for r in B]); g=np.array([float(r["n_core"]) for r in B])
v=[np.array([int(x) for x in r["window"].split(";")]) for r in B]; m=np.array([x.max() for x in v]); t=np.array([x.sum() for x in v])
rng=np.random.default_rng(1); a=[];b=[]
for _ in range(1000):
    p=rng.permutation(n); f,q=p[:n//2],p[n//2:]
    ratio=c[f].sum()/g[f].sum(); a.append((poisson.sf(c[q]-1,ratio*g[q])<1e-3).mean())
    sh=np.max(m[f]/t[f]); b.append((binom.sf(m[q]-1,t[q],sh)<1e-3).mean())
print("n",n,"pooled CPD/GRD %.4f"%(c.sum()/g.sum()),"S2 out-of-sample loss with the pooled ratio mean %.4f max %.4f"%(np.mean(a),np.max(a)),"S3b mean %.4f max %.4f"%(np.mean(b),np.max(b)))
print("uniform-detector test: P(max>=obs | share 1/25*1.6)", (binom.sf(m-1,t,1.6/25)<1e-3).sum())
for r in sorted(nb,key=lambda r:r["start"]):
    if float(r["log10_fa_m"])<=-2: print({k:r[k] for k in ("start","tgf","bin_us","n_core","n_core_m150","log10_fa_m","p_cpd","p_soft","p_det","cpd_env","nb10","lat","lon")})
