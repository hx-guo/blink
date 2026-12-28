"""Published TGFs in the cluster-stream search: did each get a best bin >= 10 us, and does it pass? usage: cleval.py"""
import csv,glob,gzip,io,json,tarfile,datetime as dt,math,collections
T="/scratchfs2/gecam/guohx/team2610/gecam/"
def ux(i):
    h,_,f=i.rstrip("Z").partition("."); return dt.datetime.strptime(h,"%Y-%m-%dT%H:%M:%S").timestamp()+float("0."+(f or "0"))
cat=[r["UT"] for r in csv.DictReader(open(T+"gecam_tgf_catalog.csv"))]
tot=collections.Counter(); new=collections.Counter(); live=0; det=[]
for p in sorted(glob.glob("ana/cl/gecam-b_*.tar")):
    d=p[-12:-4]; t=tarfile.open(p); g=lambda s:t.extractfile([m for m in t.getmembers() if m.name.endswith(s)][0]).read()
    R=list(csv.DictReader(io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(g("_pool.csv.gz")))))); H=json.loads(g("_hours.json")); live+=H["searched_seconds"]
    old=list(csv.DictReader(gzip.open(T+"run_v4/gecam-b/%s/%s_pool.csv.gz"%(d[:4],d),"rt")))
    ts=[ux(r["start"])+float(r["delay_us"])*1e-6 for r in R]; to=[ux(r["start"])+float(r["delay_us"])*1e-6 for r in old]
    print(d,"cluster stream candidates %d, fa<=1e-3 %d, fa<=1e-5 %d, bin<10us %d | event stream %d"%(len(R),sum(float(r["fa"])<=1e-3 for r in R),sum(float(r["fa"])<=1e-5 for r in R),sum(float(r["bin_us"])<10 for r in R),len(old)))
    for ut in [u for u in cat if u[:10].replace("-","")==d]:
        u=ux(ut); a=[r for r,x in zip(R,ts) if u-1e-3<=x<=u+3e-3]; b=[r for r,x in zip(old,to) if u-1e-3<=x<=u+3e-3]
        a.sort(key=lambda r:float(r["fa"])); b.sort(key=lambda r:float(r["fa"]))
        f=lambda q:" none" if not q else "bin %.1f us count %s fa %.1e"%(float(q[0]["bin_us"]),q[0]["count"],float(q[0]["fa"]))
        wide=max([float(r["bin_us"]) for r in b],default=0)
        tot["n"]+=1; tot["cl fa<=1e-3"]+=any(float(r["fa"])<=1e-3 for r in a); tot["old wide"]+=wide>=10
        print("   ",ut,"cluster:",f(a),"| event:",f(b),"widest %.1f"%wide)
print(dict(tot))
