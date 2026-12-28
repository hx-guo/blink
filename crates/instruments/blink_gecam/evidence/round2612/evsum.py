import csv,gzip,glob,sys,collections,numpy as np
tag=sys.argv[1]
def cl(rows,lab):
    if not rows: return
    F=lambda k:np.array([float(r[k]) for r in rows])
    ok=F("n_core")==F("n"); print("%-14s n %d  count reconciles %d"%(lab,len(rows),ok.sum()))
    R=[r for r,o in zip(rows,ok) if o]
    if not R: return
    rows=R; n=F("n")
    for i in "12":
        a,b=F("log_fa0"),F("log_fa"+i); print("   cut%s core share %.4f background share %.4f | events with any %d | pass -3 before %d after %d, lost %d gained %d; tier A before %d after %d"%(i,F("n_hi"+i).sum()/n.sum(),F("bg_hi"+i).mean(),(F("n_hi"+i)>0).sum(),(a<=-3).sum(),(b<=-3).sum(),((a<=-3)&(b>-3)).sum(),((a>-3)&(b<=-3)).sum(),(a<=-5).sum(),(b<=-5).sum()))
    z,ex,sh,gap=F("z"),F("expected"),F("share"),F("gap"); f=(z>5)&(ex>=20)&(sh<=.6)&(gap<.01)
    print("   GRB rule: z>5 %d, flagged %d %s"%((z>5).sum(),f.sum(),[(r["start"],r["z"],r["share"]) for r,q in zip(rows,f) if q][:12]))
    print("   refit fa_m vs table, median |diff| %.2f"%np.median(np.abs(F("log_fa0")-F("log10_fa_m"))))
for s in "abc":
    R=[]
    for p in glob.glob("ana/%s_%s_ev_*.csv.gz"%(tag,s)):
        try: R+=[r for r in csv.DictReader(gzip.open(p,"rt")) if r.get("gap")]
        except EOFError: print("incomplete",p)
    print("==",s,len(R)); cl([r for r in R if r["tgf"]],"published"); cl([r for r in R if not r["tgf"] and float(r["log10_fa_m"])<=-5],"other A"); cl([r for r in R if not r["tgf"] and float(r["log10_fa_m"])>-5],"other B")
