"""vet checks of one day against sel.py's offline values. usage: vetcmp.py <vet.json> <a|b|c>
Only the checks in the vet file are compared. Without cluster_fa among them the vet holds only candidates past S1, and so does the comparison.
Candidates are matched within 1 us: another file version of the hour moves the start by some ns."""
import bisect,csv,glob,gzip,json,math,sys
V={}
for v in json.load(open(sys.argv[1])):
    V[v["start"]]=v
print("vet rows",len(V),"flagged grb",sum(bool(v["grb"].get("flagged")) for v in V.values()),"no Z",sum(v["grb"].get("z") is None for v in V.values()))
print({k:sum(v["checks"][k]["flagged"] is True for v in V.values()) for k in next(iter(V.values()))["checks"]},"undecided",{k:sum(v["checks"][k]["flagged"] is None for v in V.values()) for k in next(iter(V.values()))["checks"]})
sod=lambda t:int(t[11:13])*3600+int(t[14:16])*60+float(t[17:].rstrip("Z")); K=sorted((sod(t),t) for t in V)
def find(t):
    x=sod(t); i=bisect.bisect_left(K,(x-1e-6,"")); return V[K[i][1]] if i<len(K) and K[i][0]<=x+1e-6 else None
has=set(next(iter(V.values()))["checks"]); day=next(iter(V))[:10]; n=0; D={k:0. for k in ("cluster_fa","cpd_excess","softer_than_background","one_detector","cpd_background") if k in has}; miss=0; flip={k:0 for k in D}
lim={"cluster_fa":lambda x:x>1e-5,"cpd_excess":lambda x:x<1e-3,"softer_than_background":lambda x:x<.05,"one_detector":lambda x:x<1e-3,"cpd_background":lambda x:x>300}
for p in glob.glob("ana/s1_%s_?_rows.csv.gz"%sys.argv[2]):
    for r in csv.DictReader(gzip.open(p,"rt")):
        if r["start"][:10]!=day or float(r["fa"])>1e-5 or ("cluster_fa" not in has and float(r["log10_fa_m"])>-5): continue
        v=find(r["start"])
        if v is None: miss+=1; continue
        n+=1; off={"cluster_fa":10**float(r["log10_fa_m"]),"cpd_excess":float(r["p_cpd"]),"softer_than_background":float(r["p_soft"]),"one_detector":float(r["p_det"]),"cpd_background":float(r["cpd_env"])}
        for k in D:
            x=v["checks"][k]["value"]
            if x is None or math.isnan(off[k]): continue
            D[k]=max(D[k],abs(x-off[k])/max(abs(off[k]),1e-300)); flip[k]+=v["checks"][k]["flagged"]!=lim[k](off[k])
print("joined",n,"missing in vet",miss,"max relative difference",{k:"%.2g"%x for k,x in D.items()},"verdict differs",flip)
