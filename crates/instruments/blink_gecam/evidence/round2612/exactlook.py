"""Counts around the GECAM-A candidates that left or came back (exactcmp.py)."""
import csv, gzip, numpy as np
from gev import window
from exactlive import blanks, heads
R={r["start"]:r for t in ("e11","e10") for w in "01" for r in csv.DictReader(gzip.open("ana/%s_a_%s_rows.csv.gz"%(t,w),"rt"))}
for r in csv.DictReader(open("ana/e1_exactcmp.csv")):
    if r["inst"]!="gecam-a": continue
    x=R[r["start"]]; ev=window("a",r["start"],-1.5,1.5); t=ev["t"]; a=float(x["delay_us"])*1e-6; b=a+float(x["bin_us"])*1e-6; h=heads(np.sort(t)); g,own,und=blanks(h,-1.5,1.5,a,b)
    print("==",r["start"],r["what"],"lfa",r["log10_fa_m_recorded"],"->",x["log10_fa_m"],"bin_us",x["bin_us"],"core",x["n_core_m150"],"bg",x["bg_n_m150"],"live",x["bg_live_s"],"env",x["cpd_env"],"p_soft",x["p_soft"],"nb10",x["nb10"],"max one det",max(map(int,x["window"].split(";"))),"of",sum(map(int,x["window"].split(";"))))
    print("   50 ms:",np.histogram(t,np.arange(-1.5,1.501,.05))[0].tolist()); print("   2 ms around:",np.histogram(t,np.arange(-.02,.0401,.002))[0].tolist()); print("   gaps n",len(g),"first",[(round(p,4),round(q,4)) for p,q in g[:6]])
