import csv, gzip, sys, numpy as np
from gev import window, grb_z, split
s,st=sys.argv[1:3]
r=[r for r in csv.DictReader(gzip.open("ana/e11_%s_catalog.csv.gz"%s,"rt")) if r["start"]==st][0]
d=split(r["stop"])[1]-split(st)[1]; ev=window(s,st,-20,20); t=ev["t"]
print("duration",d,"grb z exp ex share gap",grb_z(ev,s,0.,d))
print("1 s:",np.histogram(t,np.arange(-20,20.1,1))[0].tolist()); print("0.1 s:",np.histogram(t,np.arange(-2.5,2.51,.1))[0].tolist()); print("1 ms:",np.histogram(t,np.arange(-.01,.02,.001))[0].tolist())
print("CPD 1 s:",np.histogram(ev["cpd_t"],np.arange(-20,20.1,1))[0].tolist(),"CPD 1 ms",np.histogram(ev["cpd_t"],np.arange(-.01,.02,.001))[0].tolist())
c=(t>=0)&(t<=d); print("window n",c.sum(),"per detector",np.bincount(ev["det"][c],minlength=26)[1:].tolist(),"PI median core/bg",np.median(ev["pi"][c]),np.median(ev["pi"][np.abs(t)>.05]),"same stamp frac",(np.diff(t[c])==0).mean())
for t0 in ("10","11"):
  for k in "01":
    for q in csv.DictReader(gzip.open("ana/e%s_%s_%s_rows.csv.gz"%(t0,s,k),"rt")):
        if q["start"][:16]==st[:16]: print(t0,q["start"],q["bin_us"][:6],q["log10_fa_m_recorded"][:7],q["log10_fa_m"][:7],"f",q["live_factor"],"nb",q["nb10"])
