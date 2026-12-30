"""GTI in the hour: newest version against the largest one, for hours whose newest file is shorter."""
import glob,os,re,datetime as dt
from astropy.io import fits
A="/gecamfs/SVOM/Archived-DATA/GRM-DATA/L1B/daily"; E0=dt.datetime(2017,1,1); tot=0
for l in open("flag/odd.txt"):
    m=re.match(r"   (\d{8}) (\d\d) newest (v\d+) \S+ of (v\d+)",l)
    if not m: continue
    d=dt.datetime.strptime(m[1]+m[2],"%Y%m%d%H"); s=(d-E0).total_seconds(); g=[]
    for v in (m[3],m[4]):
        f=f"{A}/{d:%Y/%m/%d}/grm_evt/svom_grm_evt_{d:%y%m%d_%H}_{v}.fits"
        with fits.open(f,memmap=True) as H: g.append((sum(max(0,min(b,s+3600)-max(a,s)) for a,b in H["GTI"].data),sum(H[f"EVENTS0{k}"].header["NAXIS2"] for k in (1,2,3)),dt.datetime.fromtimestamp(os.path.getmtime(f)).strftime("%Y-%m-%d")))
    tot+=g[1][0]-g[0][0]; print(m[1],m[2],m[3],g[0],m[4],g[1])
print("GTI lost, h: %.2f"%(tot/3600))
