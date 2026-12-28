import csv,gzip,collections,sys
import numpy as np
tag=sys.argv[1]
for s in "abc":
    g=collections.defaultdict(list)
    for r in csv.DictReader(gzip.open("ana/%s_%s_ww.csv.gz"%(tag,s),"rt")):
        if r["fail"]!="pass" or r["tgf"]: continue
        t="A" if float(r["log10_fa_m"])<=-5 else "B"; la=abs(float(r["lat"]))
        for k in (t+" "+r["start"][:4], t+" lat "+("<15" if la<15 else "15-30" if la<30 else ">=30"), t+" fa "+("<-30" if float(r["log10_fa_m"])<-30 else "-30..-10" if float(r["log10_fa_m"])<-10 else ">-10")):
            g[k].append((int(r["assoc"]),r["cov"]=="1"))
    print("==",s); 
    for k in sorted(g): v=g[k]; c=[a for a,b in v if b]; print("  %-16s n %4d in coverage %4d assoc %3d %s"%(k,len(v),len(c),sum(c),"%.0f%%"%(100*sum(c)/len(c)) if c else "-"))
