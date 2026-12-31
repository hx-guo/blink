import csv,collections,sys
D=collections.defaultdict(list)
for r in csv.DictReader(open("ana/ccfg.csv")): D[r["day"]].append(r)
for d,R in sorted(D.items()):
    q=[r for r in R if r["rate"]]; 
    if not q: print(d,"no data"); continue
    pk=[]
    for r in q:
        x=[(float(a.split(":")[0]),int(a.split(":")[1])) for a in r["phase_top"].split(";")]; m=float(r["phase_median"]); s=[(p,round(n/max(m,1),1)) for p,n in x if n>1.3*max(m,1) and n-m>8*max(m,1)**.5]
        if s: pk.append((int(r["det"]),s[0]))
    print(d,"det",len(q),"rate %d"%(sum(int(r["rate"]) for r in q)/len(q)),"E1%",[round(float(r["e1pct_g0"])) for r in q],"peaks",pk)
