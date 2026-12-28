"""Published TGFs: best fa of any candidate in the match window, with and without the 10 us window cut."""
import csv,gzip,os,collections,datetime as dt
V="/scratchfs2/gecam/guohx/team2610/gecam/run_v4/gecam-b/"
C=collections.defaultdict(list)
for r in csv.DictReader(open("/scratchfs2/gecam/guohx/team2610/gecam/gecam_tgf_catalog.csv")): C[r["UT"][:10].replace("-","")].append(r["UT"])
s=lambda x:int(x[11:13])*3600+int(x[14:16])*60+float(x[17:].rstrip("Z"))
n=wide=anyc=0
for d,u in C.items():
    p=V+"%s/%s_pool.csv.gz"%(d[:4],d)
    if not os.path.exists(p): continue
    q=[(s(r["start"])+float(r["delay_us"])*1e-6,float(r["bin_us"]),float(r["fa"])) for r in csv.DictReader(gzip.open(p,"rt"))]
    for x in u:
        t=s(x); m=[r for r in q if t-1e-3<=r[0]<=t+3e-3]; n+=1; anyc+=bool(m); w=[r for r in m if r[1]>=10]; wide+=bool(w)
        if not w: print(x,"only narrow:",[(round(b,3),"%.2g"%f) for _,b,f in sorted(m,key=lambda r:r[2])[:3]])
print("TGFs",n,"any candidate",anyc,"with bin>=10us",wide)
