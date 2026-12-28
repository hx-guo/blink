"""Hours to search again with the version rule, the stub fix and the 999999 keV fix: list "inst day hh,hh" + memory class."""
import csv,collections,glob,json
P=collections.defaultdict(lambda: collections.defaultdict(int)); why=collections.Counter()
for r in csv.reader(open("versions.csv")): P[("gecam-"+r[0],r[1])][r[2]]=int(r[5]); why[r[0],"version"]+=1
import re
T="/scratchfs2/gecam/guohx/team2610/gecam/"; pat=re.compile(r"g([abc])g_evt_(\d{6})_(\d{2})(\d{4})?_v(\d+)\.fits$")
for s,full in (("a",25),("b",25),("c",12)):
    big=collections.defaultdict(int)
    for l in open(T+"inventory/grd_%s.txt"%s):
        z,p=l.split(None,1); m=pat.search(p.strip())
        if m: big[(m[2],m[3])]=max(big[(m[2],m[3])],int(z))
    for f in glob.glob(T+"run_v4/gecam-%s/*/*_hours.json"%s):
        day=json.load(open(f)); dd=day["date"]
        for u in day["hours"]:
            h="%02d"%u["hour"]; k=("gecam-"+s,dd); z=big[(dd[2:].replace("-",""),h)]
            bad=(u.get("reason")=="corrupt_data" and z>1e6) or (u["status"]=="searched" and u["metrics"]["n_detectors"]<full)
            if bad and h not in P[k]: P[k][h]=z; why[s,"stub/sentinel"]+=1
L=[(i,d,h,z) for (i,d),v in P.items() for h,z in v.items()]
g=lambda z:"s" if z<=2.5e9 else "m" if z<=6e9 else "x"
for c in "smx":
    q=collections.defaultdict(list)
    for i,d,h,z in L:
        if g(max(P[(i,d)].values()))==c: q[(i,d)].append(h)
    open("patch_%s.txt"%c,"w").writelines("%s %s %s\n"%(i,d,",".join(sorted(h))) for (i,d),h in sorted(q.items(),key=lambda x:hash(str(x[0])+"k")%997)); print(c,"days",len(q),"hours",sum(map(len,q.values())),"GB %.0f"%(sum(z for i,d,h,z in L if g(max(P[(i,d)].values()))==c)/1e9))
print(dict(why))
