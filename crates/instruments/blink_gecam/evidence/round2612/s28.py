import csv,gzip,numpy as np
for s,n in (("a",2),("b",8),("c",2)):
    R=[]
    with gzip.open("ana/s1_%s_selected.csv.gz"%s,"rt") as f: R=list(csv.DictReader(f))
    for lab,m in (("published",[r for r in R if r["tgf"]]),("other",[r for r in R if not r["tgf"]])):
        if m: print(s,lab,len(m),"with same-stamp CPD %d, within 100 ns %d"%(sum(float(r["cpd_same0"])>0 for r in m),sum(float(r["cpd_near100ns"])>0 for r in m)))
