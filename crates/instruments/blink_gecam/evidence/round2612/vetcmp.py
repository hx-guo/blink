"""vet checks of one day against sel.py's offline values. usage: vetcmp.py <vet.json> <a|b|c>"""
import csv,glob,gzip,json,math,sys
V={}
for v in json.load(open(sys.argv[1])):
    V[v["start"]]=v
print("vet rows",len(V),"flagged grb",sum(bool(v["grb"].get("flagged")) for v in V.values()),"no Z",sum(v["grb"].get("z") is None for v in V.values()))
print({k:sum(v["checks"][k]["flagged"] is True for v in V.values()) for k in next(iter(V.values()))["checks"]},"undecided",{k:sum(v["checks"][k]["flagged"] is None for v in V.values()) for k in next(iter(V.values()))["checks"]})
day=next(iter(V))[:10]; n=0; D={k:0. for k in ("cluster_fa","cpd_excess","softer_than_background","one_detector","cpd_background")}; miss=0; flip={k:0 for k in D}
V0=0; lim={"cluster_fa":lambda x:x>1e-5,"cpd_excess":lambda x:x<1e-3,"softer_than_background":lambda x:x<.05,"one_detector":lambda x:x<1e-3,"cpd_background":lambda x:x>300}
for p in glob.glob("ana/s1_%s_?_rows.csv.gz"%sys.argv[2]):
    for r in csv.DictReader(gzip.open(p,"rt")):
        if r["start"][:10]!=day or float(r["fa"])>1e-5: continue
        v=V.get(r["start"])
        if v is None: miss+=1; continue
        n+=1; off={"cluster_fa":10**float(r["log10_fa_m"]),"cpd_excess":float(r["p_cpd"]),"softer_than_background":float(r["p_soft"]),"one_detector":float(r["p_det"]),"cpd_background":float(r["cpd_env"])}
        for k in D:
            x=v["checks"][k]["value"]
            if x is None or math.isnan(off[k]): continue
            D[k]=max(D[k],abs(x-off[k])/max(abs(off[k]),1e-300)); flip[k]+=v["checks"][k]["flagged"]!=lim[k](off[k])
print("joined",n,"missing in vet",miss,"max relative difference",{k:"%.2g"%x for k,x in D.items()},"verdict differs",flip)
