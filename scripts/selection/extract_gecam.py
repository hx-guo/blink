"""GECAM selection-chain rows (round2612/gecam/ana, sel.py + ww.py) -> pool npz.

    python extract_gecam.py ANA_DIR SAT OUT.npz

fa is fa_m (P(X >= k) of 150 ns clusters). veto = fails one of the chain steps S2-S5. Lightning exists for
fa_m <= 1e-3 only (cover = False elsewhere).
"""
import csv, glob, gzip, sys
import numpy as np
from extract_pools import save, unix

ana, sat, out = sys.argv[1:4]
rd = lambda f: csv.DictReader(gzip.open(f, 'rt'))
ww = {r['start']: r for r in rd(f'{ana}/s1_{sat}_ww.csv.gz')}
fl = lambda x: float(x) if x else np.nan
rows, pub = [], []
for f in sorted(glob.glob(f'{ana}/s1_{sat}_[0-9]_rows.csv.gz')):
    for r in rd(f):
        lfa, alt = fl(r['log10_fa_m']), fl(r['alt_km'])
        if not (lfa <= 1 and 100 < alt < 900):
            continue
        ok = fl(r['p_cpd']) >= 1e-3 and fl(r['p_soft']) >= .05 and fl(r['p_det']) >= 1e-3 and not fl(r['cpd_env']) > 300 and fl(r['nb10']) <= 1
        w = ww.get(r['start'])
        dur = fl(r['bin_us']) * 1e-6
        rows.append((unix(r['start']), max(10.0 ** max(lfa, -299.), 1e-299), fl(r['n_core_m150']), dur, fl(r['lam_m']), fl(r['lat']), fl(r['lon']),
                     bool(w and w['assoc'] == '1'), float(w['chance'] or 0) if w else 0., bool(w and w['cov'] not in ('0', 'False', '')), not ok))
        pub.append(bool(r['tgf']))
live = sum(float(r['searched_s']) for f in glob.glob(f'{ana}/s1_{sat}_[0-9]_ledger.csv') for r in csv.DictReader(open(f)))
o = np.argsort([r[0] for r in rows])
save(out, rows, live=live / 86400 / 365.25, published=np.array(pub)[o])
print(f'  live {live / 86400 / 365.25:.3f} yr')
