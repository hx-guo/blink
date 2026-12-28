from gev import *
import json, os
EVENTS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "events.json")))  # times are kept out of the code
for ut in EVENTS["gti"]:
    b,f=split(ut); m=(b-EPOCH["b"]).total_seconds()+f; p=find("b","g",b.replace(minute=0,second=0))
    with fits.open(p,memmap=True,lazy_load_hdus=True) as h: g=[(float(a),float(c)) for a,c in zip(h["GTI"].data["START"],h["GTI"].data["STOP"])]
    print(ut,"inside" if any(a<=m<=c for a,c in g) else "OUTSIDE","GTI rel (s):",[(round(a-m,1),round(c-m,1)) for a,c in g], p[-28:])
