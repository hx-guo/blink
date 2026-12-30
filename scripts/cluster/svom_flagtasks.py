"""Hour list for the FLAG / equal-time-stamp check: catalogue hours, every 25th day, the largest files, 2026-04-26, all hours
excluded for time reversals. usage: flagtasks.py <catalog.csv>; writes flag_hours.txt (day hour sets) and flag_cat.csv"""
import csv,sys,glob,tarfile,json,collections,datetime as dt,os
A="/gecamfs/SVOM/Archived-DATA/GRM-DATA/L1B/daily"
R=list(csv.DictReader(open(sys.argv[1]))); print("catalogue rows",len(R)); T=collections.defaultdict(set)
w=csv.writer(open("flag_cat.csv","w")); w.writerow(["start","stop"])
for r in R: w.writerow([r["start"],r["stop"]]); T[r["start"][:10],int(r["start"][11:13])].add("cat")
H={}
for f in sorted(glob.glob("out_full*/w*.tar")):
    with tarfile.open(f) as t:
        for m in t:
            if m.name.endswith("_hours.json") and m.name[-19:-11] not in H: H[m.name[-19:-11]]=json.load(t.extractfile(m))["hours"]
D=sorted(H); assert len(D)==903; size=[]
for i,d in enumerate(D):
    q=f"{d[:4]}-{d[4:6]}-{d[6:]}"; F={}
    for f in glob.glob(f"{A}/{d[:4]}/{d[4:6]}/{d[6:]}/grm_evt/*.fits"): F.setdefault(int(os.path.basename(f).split("_")[4]),[]).append(f)
    for r in H[d]:
        h=r["hour"]
        if h in F: size.append((os.path.getsize(max(F[h])),q,h))
        if h in F and (i%25==0 or q=="2026-04-26"): T[q,h].add("sample" if i%25==0 else "highrate")
        if h in F and r.get("reason")=="unordered_events": T[q,h].add("unordered")
size.sort(reverse=True)
for s,q,h in size[:60]: T[q,h].add("highrate")
print("files",len(size),"total TB %.2f"%(sum(x[0] for x in size)/1e12),"largest GB",[round(x[0]/1e9,2) for x in size[:5]],"60th",round(size[59][0]/1e9,2))
z={(q,h):s for s,q,h in size}; print("hours",len(T),"TB %.2f"%(sum(z.get(k,0) for k in T)/1e12),collections.Counter(x for v in T.values() for x in v))
open("flag_hours.txt","w").writelines(f"{q} {h} {'+'.join(sorted(v))}\n" for (q,h),v in sorted(T.items()))
