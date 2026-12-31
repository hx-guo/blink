import csv, gzip, numpy as np
from scipy.stats import norm, poisson
for s in "abc":
    C={r["start"]:r for r in csv.DictReader(gzip.open("ana/e11_%s_catalog.csv.gz"%s,"rt"))}; W={r["start"]:r for r in csv.DictReader(gzip.open("ana/e11_%s_ww.csv.gz"%s,"rt"))}
    E={r["start"]:r for r in csv.DictReader(gzip.open("ana/e11_%s_ev_0.csv.gz"%s,"rt"))}; z=[(float(E[k]["z"]),k) for k in C if k in E]
    a=np.array([x[0] for x in z]); print(s.upper(),"catalogue",len(C),"z<-5:",int((a<-5).sum()),"-5..-3:",int(((a>=-5)&(a<-3)).sum()),"expected below -3 by chance %.1f"%(len(a)*norm.cdf(-3)))
    for v,k in sorted(z):
        if v<-5: print("  ",k,"z",v,"gap",E[k]["gap"],"expected",E[k]["expected"],"lfa",C[k]["log10_fa_m"][:6],"ww",W[k]["assoc"] if k in W and W[k]["cov"]=="1" else "-","pub",C[k]["tgf"][:10],"lat",C[k]["lat"][:5],"lon",C[k]["lon"][:6])
