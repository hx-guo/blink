import csv,gzip,datetime as dt,sys
sys.path.insert(0,"."); import gev, gev_before as old
n=0; hit=[]
for s in "abc":
    seen={}
    for r in csv.DictReader(gzip.open("ana/e11_%s_catalog.csv.gz"%s,"rt")):
        h=dt.datetime.strptime(r["start"][:13],"%Y-%m-%dT%H")
        if h not in seen: seen[h]=[k for k in "gc" if gev.find(s,k,h)!=old.find(s,k,h)]; n+=1
        if seen[h]: hit.append((s,r["start"][:23],seen[h],r["undecided"],r["tgf"][:10]))
print("hours",n,"events whose file changes",len(hit)); [print(" ",*x) for x in hit]
