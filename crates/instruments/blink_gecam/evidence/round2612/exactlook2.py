"""Cluster rates on both sides of the candidates that came back into the catalogue. usage: exactlook2.py <tag of exact.sh> <sat>"""
import csv, gzip, sys, numpy as np
from gev import window
from exactlive import heads
T,s=sys.argv[1:3]; N={r["start"] for r in csv.DictReader(open("ana/%s_exactcmp.csv"%T)) if r["what"]=="new" and r["inst"][-1]==s}
R=[r for r in csv.DictReader(gzip.open("ana/%s1_%s_catalog.csv.gz"%(T,s),"rt")) if r["start"] in N]
for r in R:
    print(r["start"],r["stop"],{k:r[k] for k in ("count","mean","delay_us","bin_us","n_core","n_core_m150","bg_n","bg_n_m150","bg_live_s","live_factor","log10_fa_m","log10_fa_m_recorded","n","n_bg","nb10","grd_live")})
    ev=window(s,r["start"],-1.2,1.2); t=ev["t"]; a=float(r["delay_us"])*1e-6; b=a+float(r["bin_us"])*1e-6; c=(t>=a)&(t<=b)
    for lo,hi in ((a,b),(a-.5,a-.005),(b+.005,b+.5),(b+.005,b+.1),(a-.1,a-.005)):
        x=t[(t>=lo)&(t<=hi)]; h=len(heads(x)); d=np.diff(x); print("   %.4f..%.4f events/s %.0f clusters/s %.0f events per cluster %.2f same stamp %.3f detectors %d gain0 %.2f"%(lo,hi,len(x)/(hi-lo),h/(hi-lo),len(x)/max(h,1),(d==0).mean(),len(set(ev["det"][(t>=lo)&(t<=hi)])),(ev["gain"][(t>=lo)&(t<=hi)]==0).mean()))
