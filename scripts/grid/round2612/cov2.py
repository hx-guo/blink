import numpy as np,glob,json,csv
exec(open('cov.py').read().split("T=[]")[0])
rows=[]
for f in glob.glob('sv/survey_*.npz'):
    if int(f.split('_')[1].split('.')[0])<=6: rows.append(np.load(f)['rows'])
r=np.concatenate(rows); met,live,lon,lat,alt,L,rate=r.T[:7]; ok=np.isfinite(lat)&(L<3)&(rate<3930*np.maximum(live,.5)); summ('03B (positioned, clean, ~all to 2024-02)',met[ok],lat[ok],lon[ok],live[ok])
z=np.load('cov11.npz'); T,A,O=z['T'],z['A'],z['O']
# HXMT catalogue as a TGF climatology: rate map per 5 deg lat x 30 deg lon is too sparse for LST; use lat x lon density of 03B A events only as a cross check
S=[s for f in glob.glob('r1/data/GRID-11B/*/*/*_signals.json')+glob.glob('f11/data/GRID-11B/*/*/*_signals.json') for s in json.load(open(f)) if s['false_positive_per_year']<=1e-5 and abs(s['position']['latitude'])<35]
print('11B TGF-like',len(S))
