"""Catalogue events by the phase of the best bin within the second. usage: py.sh phase.py <tag>"""
import csv,gzip,sys,collections,numpy as np
from scipy.stats import poisson
T=sys.argv[1]
for s in "abc":
    R=list(csv.DictReader(gzip.open("ana/%s_%s_catalog.csv.gz"%(T,s),"rt"))); W={r["start"]:r for r in csv.DictReader(gzip.open("ana/%s_%s_ww.csv.gz"%(T,s),"rt"))}
    ph=np.array([(float("0."+r["start"].rstrip("Z").split(".")[1])+float(r["delay_us"])*1e-6)%1 for r in R]); h=np.histogram(ph,np.arange(0,1.0001,.01))[0]; m=len(R)/100
    print(s.upper(),len(R),"10 ms phase bins, mean %.2f; bins with p < 1e-3:"%m,[(round(i/100,2),int(x)) for i,x in enumerate(h) if poisson.sf(x-1,m)<1e-3])
    lock=lambda p:(p<.01)|(p>=.90)&(p<.915)
    if s=="c":
        for a,b in (("2020","2022-08-01"),("2022-08-01","2022-10-01"),("2022-10-01","2030")):
            q=[(r,p) for r,p in zip(R,ph) if a<=r["start"][:10]<b]; l=[(r,p) for r,p in q if lock(p)]; print("  ",a,b,"events",len(q),"phase 0-.01 or .90-.915:",len(l),"expected %.1f"%(len(q)*.025),"| lightning in/out:",sum(W[r["start"]]["assoc"]=="1" for r,_ in l if r["start"] in W),"/",sum(W[r["start"]]["assoc"]=="1" for r,p in q if not lock(p) and r["start"] in W))
        for r,p in zip(R,ph):
            if "2022-08-01"<=r["start"][:10]<"2022-10-01": print("     ",r["start"][:23],"phase %.4f"%p,"grd",r["grd_live"],"core",r["n_core"],"hard",r["hard_core"],"hit",r["n_det_hit"],"lfa",r["log10_fa_m"][:6],"ww",W.get(r["start"],{}).get("assoc"))
