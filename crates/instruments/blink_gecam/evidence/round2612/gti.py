from gev import *
for ut in ['2021-04-25T22:31:42.346340','2021-06-21T22:38:57.377719','2021-08-09T05:40:44.260704','2021-10-05T10:16:04.302001','2021-12-13T23:34:18.149995','2022-06-15T18:06:04.110702','2021-10-21T15:36:52.734478']:
    b,f=split(ut); m=(b-EPOCH["b"]).total_seconds()+f; p=find("b","g",b.replace(minute=0,second=0))
    with fits.open(p,memmap=True,lazy_load_hdus=True) as h: g=[(float(a),float(c)) for a,c in zip(h["GTI"].data["START"],h["GTI"].data["STOP"])]
    print(ut,"inside" if any(a<=m<=c for a,c in g) else "OUTSIDE","GTI rel (s):",[(round(a-m,1),round(c-m,1)) for a,c in g], p[-28:])
