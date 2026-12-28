"""Calibration-line energy in every archived version of one hour, and the CALDB gain files around it."""
import glob,os,time,numpy as np
from astropy.io import fits
A="/gecamfs/SVOM/Archived-DATA/GRM-DATA/L1B/daily"
for d in ("2024/09/29","2024/12/18","2025/01/17","2025/03/02","2025/03/08","2025/03/18"):
    fs=sorted(glob.glob(f"{A}/{d}/grm_evt/*_v*")); hrs=sorted({os.path.basename(f)[20:22] for f in fs})
    multi=[h for h in hrs if sum(os.path.basename(f)[20:22]==h for f in fs)>1]
    print(d,"files",len(fs),"hours with several versions",multi)
    for f in [f for f in fs if os.path.basename(f)[20:22]==(multi or hrs)[0]]:
        with fits.open(f) as h:
            x=h["EVENTS01"].data; pi=np.asarray(x["PI"]); ac=(np.asarray(x["ANTI_COIN"])==1)&(np.asarray(x["EVT_TYPE"])==0); eb=h["EBOUNDS"].data
            mid=(np.asarray(eb["E_MIN"],float)+np.asarray(eb["E_MAX"],float))/2; e=mid[pi[ac&(pi>=0)&(pi<256)]]
            b=np.histogram(e,np.arange(30,90,1.))[0]; c=30.5+np.argmax(np.convolve(b,np.ones(3),"same"))
            for _ in range(8): c=e[abs(e-c)<8].mean()
            print("  ",os.path.basename(f),time.strftime("%F",time.gmtime(os.path.getmtime(f))),h["EVENTS01"].header["CAL_FILE"][:44],"n=%d line %.2f"%(len(pi),c))
C="/gecamfs/SVOM/soft/CALDB/data/svom/grm/bcf/c2e/"
for ep in ("2024/12/01","2024/12/17","2025/01/01","2025/01/15","2025/02/15","2025/03/01","2025/04/01","2025/05/01"):
    for f in sorted(glob.glob(C+ep+"/c2e_g01H*")):
        r=fits.open(f)[1].data[0]; print(os.path.basename(f),time.strftime("%F",time.gmtime(os.path.getmtime(f))),r["HV_INTV"],np.round(np.atleast_1d(r["COEFFX1"]),4),np.round(np.atleast_1d(r["COEFFX0"]),2))
