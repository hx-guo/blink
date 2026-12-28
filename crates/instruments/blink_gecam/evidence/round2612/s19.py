import csv,gzip,glob
for s in "bc":
    A={r["start"]:r for r in csv.DictReader(gzip.open("ana/s1_%s_ww.csv.gz"%s,"rt"))}
    R=[r for p in glob.glob("ana/s1_%s_ev_*.csv.gz"%s) for r in csv.DictReader(gzip.open(p,"rt")) if r.get("gap")]
    R=[r for r in R if not r["tgf"] and r["n"]==r["n_core"] and r["start"] in A and A[r["start"]]["cov"]=="1" and float(r["log_fa0"])<=-3]
    for t,f in (("A",lambda x:x<=-5),("B",lambda x:x>-5)):
        Q=[r for r in R if f(float(r["log10_fa_m"]))]
        for i in "12":
            for lab,v in (("lost",[r for r in Q if float(r["log_fa"+i])>-3]),("kept",[r for r in Q if float(r["log_fa"+i])<=-3])):
                k=sum(int(A[r["start"]]["assoc"]) for r in v); print(s,t,"cut"+i,lab,len(v),"assoc",k,"%.0f%%"%(100*k/max(len(v),1)))
    fl=lambda r:float(r["z"])>5 and float(r["expected"])>=20 and float(r["share"])<=.6 and float(r["gap"])<.01
    v=[r for r in R if fl(r)]; print(s,"GRB-flagged in coverage",len(v),"assoc",sum(int(A[r["start"]]["assoc"]) for r in v))
