import csv, collections, json, glob, tarfile
E=[r for r in csv.DictReader(open("ana/gap_v4.csv")) if r["error"]]; print(collections.Counter((r["inst"],r["error"]) for r in E))
c=collections.Counter(); odd=[]
for r in E:
    d=r["day"].replace("-","")
    for p in glob.glob("/scratchfs2/gecam/guohx/team2610/gecam/run_v4/%s/*/%s_hours.json"%(r["inst"],d)):
        for u in json.load(open(p))["hours"]:
            if u["hour"]==int(r["hour"]):
                c[(u["status"],u["searched_seconds"]>0)]+=1
                if u["searched_seconds"]>0: odd.append((r["inst"],d,r["hour"],u["searched_seconds"]))
print("old search",c,odd[:9])
X={(r["inst"],r["start"][:13]) for r in csv.DictReader(open("ana/e1_list.csv"))}; print("candidates in these hours",sum((r["inst"],r["day"]+"T"+r["hour"]) in X for r in E))
P={(r["inst"],r["day"],r["hour"]):r for r in csv.DictReader(open("ana/pile0.csv"))}
print("gti_s in pile0",collections.Counter(P[(r["inst"],r["day"],r["hour"])]["gti_s"] for r in E).most_common(4))
h=collections.Counter(); D={(r["inst"],r["start"][:13]) for r in csv.DictReader(open("ana/exact.csv"))}
for k in X: h[(k[0],k in D)]+=1
print("exact hours",h); e=lambda S:sum(float(P[(i,s[:10],s[11:13])]["n_events"]) for i,s in S); print("events done/all %.3g %.3g"%(e(X&D),e(X)))
