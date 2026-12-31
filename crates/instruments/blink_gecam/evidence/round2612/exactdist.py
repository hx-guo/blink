import csv, collections, numpy as np
E=list(csv.DictReader(open("ana/exact.csv"))); COL=["inst","start","stop","t0_us","bin_us","bg_live_s","w9"]
S={tuple(r[c] for c in COL) for r in E}; L=list(csv.DictReader(open("ana/e1_list.csv"))); m=[r for r in L if tuple(r[c] for c in COL) not in S]
print("list",len(L),"missing",len(m),collections.Counter((r["inst"],r["start"][:13]) for r in m),m[:2]); K={tuple(r[c] for c in COL) for r in L}
G=collections.defaultdict(set)
for r in csv.DictReader(open("ana/gap_v4.csv")): G[(r["inst"],r["day"])].add(r["hour"])
for s in ("gecam-a","gecam-b","gecam-c"):
    q=[r for r in E if r["inst"]==s and tuple(r[c] for c in COL) in K]; f=np.array([float(r["factor"]) for r in q]); c=f>1; h=collections.Counter((r["start"][:13]) for r,x in zip(q,c) if x)
    cut=np.array([float(r["bg_live_s"])-float(r["live_exact"]) for r in q])
    print(s,len(q),"changed",c.sum(),"hours",len(h),"top",h.most_common(6),"factor pct",np.percentile(f[c],[1,10,50,90,99,100]).round(3) if c.any() else "", "gaps",collections.Counter(int(r["gaps"]) for r,x in zip(q,c) if x).most_common(8),"removed ms pct",(1e3*np.percentile(cut[c],[1,10,50,90,99])).round(2),"undecided",sum(int(r["undecided"])>0 for r in q),"own",sum(int(r["own_blanks"])>0 for r in q),"det>1.05",sum(float(r["factor_det"])>1.05 and float(r["factor"])==1 for r in q))
    scanned=sum((s,r["start"][:10]) in G and r["start"][11:13] in G[(s,r["start"][:10])] for r,x in zip(q,c) if x); print("   changed in scanned (old-program) hours",scanned)
