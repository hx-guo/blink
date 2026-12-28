import os,re,collections,json,glob
T="/scratchfs2/gecam/guohx/team2610/gecam/"; pat=re.compile(r"g([abc])g_evt_(\d{6})_(\d{2})(\d{4})?_v(\d+)\.fits$")
f=open("versions.csv","w")
for s in "abc":
    H=collections.defaultdict(dict)
    for l in open(T+"inventory/grd_%s.txt"%s):
        z,p=l.split(None,1); m=pat.search(p.strip())
        if m: H[(m[2],m[3])][(int(m[5]),os.path.basename(p.strip()))]=int(z)
    multi=[k for k,v in H.items() if len(v)>1]; bad=[]; c=collections.Counter()
    for k in multi:
        v=H[k]; top=v[max(v)]; mx=max(v.values())
        r=top/mx
        c["<0.5" if r<.5 else "<0.9" if r<.9 else "<0.99" if r<.99 else "ok"]+=1
        if r<.99: bad.append((k,r)); f.write("%s,20%s-%s-%s,%s,%.4f,%d,%d,%s\n"%(s,k[0][:2],k[0][2:4],k[0][4:],k[1],r,top,mx,"|".join("%s:%d"%(a[1][18:-5],b) for a,b in sorted(v.items()))))
    print(s,"hours",len(H),"multi-version",len(multi),dict(c),"by year",dict(collections.Counter(k[0][:2] for k,r in bad)),"GB lost %.0f"%(sum(max(H[k].values())-H[k][max(H[k])] for k,r in bad)/1e9))
