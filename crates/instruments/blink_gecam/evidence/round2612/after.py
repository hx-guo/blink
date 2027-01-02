"""Checks that go with the final statistics: bad position rows and live time, the published TGFs one by one, z < -5, hours of the catalogue. usage: after.py <tag>"""
import csv,gzip,sys,json,collections,datetime as dt
t=sys.argv[1]; f=lambda r,c: float(r[c] or 0)
A=list(csv.DictReader(open("ana/audit2.csv"))); q=[r for r in A if "raw" in r["match"]]
for i in ("gecam-a","gecam-b","gecam-c"):
    z=[r for r in q if r["inst"]==i]; print("bad rows",i,len(z),"no position s as read %.0f, good rows only %.0f, hours that differ %d, GTI %.0f"%(sum(f(r,"pos_used_lack_s") for r in z),sum(f(r,"pos_lack_s") for r in z),sum(abs(f(r,"pos_used_lack_s")-f(r,"pos_lack_s"))>.5 for r in z),sum(f(r,"gti_in_hour") for r in z)),[(r["day"],r["hour"],r["pos_used_lack_s"],r["pos_lack_s"]) for r in z if abs(f(r,"pos_used_lack_s")-f(r,"pos_lack_s"))>.5][:5])
def sec(s): h,_,x=s.rstrip("Z").partition("."); return dt.datetime.fromisoformat(h+"+00:00").timestamp()+float("0."+(x or "0"))
C=list(csv.DictReader(gzip.open("ana/%s_b_catalog.csv.gz"%t,"rt"))); R=list(csv.DictReader(gzip.open("ana/%s_b_rejected.csv.gz"%t,"rt"))); cs=[(sec(r["start"]),r) for r in C]; rs=[(sec(r["start"]),r) for r in R]
P=[r["UT"] for r in csv.DictReader(open("/scratchfs2/gecam/guohx/team2610/gecam/gecam_tgf_catalog.csv"))]; n=collections.Counter(); print("published",len(P))
for u in P:
    z=sec(u); a=[r for s,r in cs if abs(s-z)<.01]; b=[r for s,r in rs if abs(s-z)<.01]
    k="in catalogue" if any(r["tgf"] for r in a) else "in catalogue, outside the match window" if a else "rejected" if b else "no listed candidate"; n[k]+=1
    if k!="in catalogue": print("  ",u,k,[(r["start"],r["log10_fa_m"],r.get("reason")) for r in (a or b)][:2])
print(dict(n))
for s in "abc":
    E={r["start"]:r for r in csv.DictReader(gzip.open("ana/%s_%s_ev_0.csv.gz"%(t,s),"rt"))}; K=list(csv.DictReader(gzip.open("ana/%s_%s_catalog.csv.gz"%(t,s),"rt"))); W={r["start"]:r for r in csv.DictReader(gzip.open("ana/%s_%s_ww.csv.gz"%(t,s),"rt"))}
    for r in K:
        e=E.get(r["start"])
        if e and float(e["z"])<-5: print("z<-5",s,r["start"],e["z"],r["log10_fa_m"],r["bin_us"],"assoc",W[r["start"]]["assoc"],"cov",W[r["start"]]["cov"],"gap",e["gap"])
    x=sorted(sec(r["start"]) for r in K); print(s,"events within 1 s of another",sum(b-a<1 for a,b in zip(x,x[1:])),"rows not GRB-judged",sum("grb" in r["undecided"] for r in K))
    with gzip.open("ana/%s_%s_rejected.csv.gz"%(t,s),"rt") as g: print("  high lat rejected",sum(r["reason"]=="high_latitude" for r in csv.DictReader(g)) if s=="c" else "")
