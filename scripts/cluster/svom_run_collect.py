"""One row per vetted candidate, one row per day (exposure ledger), and the summed exposure maps."""
import sys,glob,json,csv,os,collections
D,B=sys.argv[1:3]
v=csv.writer(open(B+"/vet_v10.csv","w")); v.writerow("start,stop,fa,z,obs,exp,share".split(","))
h=csv.writer(open(B+"/days_v10.csv","w")); h.writerow("day,n_signals,hours_searched,unordered,missing,other,searched_s,live_s,dropout_s,noeph_s".split(","))
M=collections.Counter(); L=collections.Counter()
for f in sorted(glob.glob(D+"/SVOM_GRM/*/*/*_hours.json")):
    j=json.load(open(f)); x=f.replace("_hours","_exposure"); e=json.load(open(x)) if os.path.exists(x) else dict(live_seconds=0.,no_ephemeris_seconds=0.,map=[],lst=[]); s=json.load(open(f.replace("_hours","_signals")))
    st=collections.Counter(r["status"] if r["status"]=="searched" else r["reason"] for r in j["hours"])
    dr=sum(r.get("metrics",{}).get("dropout_seconds",0) for r in j["hours"] if r["status"]=="searched")
    o=sum(st.values())-st["searched"]-st["unordered_events"]-st["missing_data"]
    h.writerow([os.path.basename(f)[:8],len(s),st["searched"],st["unordered_events"],st["missing_data"],o,j["searched_seconds"],"%.3f"%e["live_seconds"],"%.3f"%dr,"%.1f"%e["no_ephemeris_seconds"]])
    for a,b,c in e["map"]: M[a,b]+=c
    for a,b,c in e["lst"]: L[a,b]+=c
    for r in json.load(open(f.replace("_hours","_vet"))):
        g=r["grb"]; v.writerow([r["start"],r["stop"],r["false_positive_per_year"],"" if g["z"] is None else "%.3f"%g["z"],g["observed"],"%.2f"%g["expected"],"%.3f"%r["det_share_max"]])
json.dump({"map":[[a,b,round(c,1)] for (a,b),c in sorted(M.items())],"lst":[[a,b,round(c,1)] for (a,b),c in sorted(L.items())]},open(B+"/exposure_v10.json","w"))
