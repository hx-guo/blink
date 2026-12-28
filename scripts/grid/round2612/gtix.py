import glob,os,re,sys,numpy as np,warnings; warnings.filterwarnings('ignore')
from astropy.io import fits
G="/gecamfs/Exchange/GSDC/missions/GRID"
def vf(s,p,d):
    b=f"{G}/{s}/{p}/{d}"
    if not os.path.isdir(b): return []
    v=sorted(x for x in os.listdir(b) if os.path.isdir(f"{b}/{x}")); return sorted(glob.glob(f"{b}/{v[-1]}/*.fits")) if v else []
for s in ("GRID-03B","GRID-04"):
    for day in sorted(x[-10:] for x in glob.glob(f"{G}/{s}/fits7/20??/??/??")):
        P={re.search(r'\d{10}_\d{10}',f).group(0):f for f in vf(s,"fits8",day) if re.search(r'\d{10}_\d{10}',f)}
        for f in vf(s,"fits7",day):
            k=re.search(r'\d{10}_\d{10}',f)
            if not k: continue
            k=k.group(0)
            try:
                with fits.open(f,memmap=True) as h:
                    g=h["GTI"].data; e0=[h[f"EVENTS{i}"].data["TIME"] for i in range(4)]; a=min(float(x[0]) for x in e0 if len(x)); b=max(float(x[-1]) for x in e0 if len(x)); gs,ge=float(g["START"].min()),float(g["STOP"].max())
                pa=pb=n=np.nan
                if k in P:
                    with fits.open(P[k]) as h: z=h[1].data["TIME"]; pa,pb,n=float(z[0]),float(z[-1]),len(z)
                print("G",s,k,"%.6f %.6f %.6f %.6f %.6f %.6f"%(gs,ge,a,b,pa,pb),n)
            except Exception as e: print("ERR",f[-45:],e)
print("DONE")
