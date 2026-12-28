"""Compare the contents of the highest and the largest version of an hour: rows, span, duplicate rows, agreement on shared time."""
import csv,random,glob
from gev import *
R=[r for r in csv.reader(open("versions.csv"))]
random.seed(2); pick=[]
for lo,hi,n in ((.001,.5,5),(.5,.9,6),(.9,.985,5),(.985,.99,1)):
    q=[r for r in R if lo<=float(r[3])<hi]; pick+=random.sample(q,min(n,len(q)))
for s,d,h,r,*_ in pick:
    b=dt.datetime.strptime(d+h,"%Y-%m-%d%H"); hp=find(s,"g",b); fs=glob.glob(hp[:hp.rindex("_v")]+"_v*.fits"); 
    # both spellings of the hour
    fs=set(fs)|set(glob.glob(os.path.dirname(hp)+"/g%sg_evt_%s_%s*_v*.fits"%(s,b.strftime("%y%m%d"),h)))
    big=max(fs,key=os.path.getsize); o=[]
    for p in (hp,big):
        with fits.open(p,memmap=True,lazy_load_hdus=True) as x: g=sum(float(a[1])-float(a[0]) for a in x["GTI"].data); dd=x[0].header.get("DATE")
        T=dict(tables(p)); n=[0 if t is None else len(t) for t in T.values()]; k=max(T,key=lambda i:0 if T[i] is None else len(T[i])); t=T[k]
        if t is None: o.append((sum(n),0)); continue
        m=min(len(t),4000000); z=np.array(t[:m]); u=len(np.unique(z)); tt=np.asarray(t["TIME"][::1000],float); live=len(np.unique(np.floor(tt)))
        o.append((sum(n),sum(v>0 for v in n),"gti %.0f s, seconds with data %d, dup rows %.4f, %s"%(g,live,1-u/m,dd)))
    print(s,d,h,r,"\n   top",o[0],"\n   big",o[1])
