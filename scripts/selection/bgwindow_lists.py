"""Input lists of bgwindow.py.    python bgwindow_lists.py DATA_DIR OUT_CSV
kinds: cat (catalogue; name = truth flags), ctrl (same place, 30/60/120 s away), pool (pool candidates that are not in the
catalogue, inside GBM-triggered GRB/SGR), scan (every 0.5 s from -4 to +20 s around triggered GRBs and SGRs)."""
import csv, datetime as D, gzip, io, sys, tarfile
import numpy as np
from extract_pools import unix

B, out = sys.argv[1:3]
S = B + '/selection/'
rows, rng = [], np.random.default_rng(2612)
def iso(t0, dt):                       # shift a UTC string by dt s, digits kept
    h, f = t0.rstrip('Z').split('.') if '.' in t0 else (t0.rstrip('Z'), '0')
    q = round((float('0.' + f) + dt) * 1e6)
    s, u = divmod(q, 10**6)
    return (D.datetime.strptime(h, '%Y-%m-%dT%H:%M:%S') + D.timedelta(seconds=s)).strftime('%Y-%m-%dT%H:%M:%S') + '.%06d' % u
def dur(a, b): return '%.7f' % max(unix(b) - unix(a), 0)
cat, pool = {}, {}
# GBM 2012-2020: final list; lightning flag from the pool
P = {r['start']: r for r in csv.DictReader(open(B + '/gbm/pool_v2.csv'))}
t = tarfile.open(B + '/gbm/cat6.tgz')
C = [r for r in csv.DictReader(io.TextIOWrapper(t.extractfile('cat_all/catalog.csv'))) if r['status'] == 'final' and r['start'] < '2021']
cat['GBM'] = [(r['start'], dur(r['start'], r['stop']), 'ww' if P[r['start']]['assoc'] == '1' else '') for r in C]
pool['GBM'] = [(r['start'], dur(r['start'], r['stop'])) for r in P.values() if r['pair'] != '1' and r['gap'] != '1']
# SVOM v10: p_tgf >= 0.9
v = {r['start']: r for r in csv.DictReader(open(S + 'raw/svom_v10/vet_v10r1.csv'))}
z, c = np.load(S + 'pools/svom_v10.npz'), np.load(S + 'out_v10/cand_svom.npz')
ta, aa = c['t'][c['p'] >= .9], {}
for k, r in v.items():
    i = np.abs(ta - unix(k)).argmin()
    if abs(ta[i] - unix(k)) < 1e-6:
        cat.setdefault('SVOM', []).append((k, dur(k, r['stop']), 'ww' if z['assoc'][np.abs(z['t'] - unix(k)).argmin()] else ''))
pool['SVOM'] = [(k, dur(k, r['stop'])) for k, r in v.items()]
for s in 'abc':
    g = lambda k: list(csv.DictReader(gzip.open(f'{S}raw/gecam_e11/e11_{s}_{k}.csv.gz', 'rt')))
    W = {r['start'] for r in g('ww') if r['assoc'] == '1'}
    n = 'GECAM-' + s.upper()
    cat[n] = [(r['start'], dur(r['start'], r['stop']), ' '.join(['pub'] * bool(r['tgf']) + ['ww'] * (r['start'] in W))) for r in g('catalog')]
    pool[n] = [(r['start'], dur(r['start'], r['stop'])) for r in g('rejected')]
for r in csv.DictReader(open(B + '/grid/list_grid.csv')):
    cat.setdefault(r['sat'], []).append((r['start'], dur(r['start'], r['stop']), 'ww' if r['lightning'] else ''))
add = lambda *x: rows.append(x)
for n, L in cat.items():
    for t0, d, f in L:
        add(n, 'cat', f, t0, d)
        for o in (-120, -60, -30, 30, 60, 120):
            add(n, 'ctrl', f'{t0} {o:+d}', iso(t0, o), d)
T = [l.split('|') for l in open(B + '/hxmt/fermigtrig_20261228.txt').read().splitlines()[1:] if l.count('|') == 3]
T = [(a.strip(), (float(m) - 40587) * 86400, k.strip()) for a, m, k, _ in T if k.strip() in ('GRB', 'SGR')]
span = {'GBM': ('2012-11', '2021')}
for n in cat:
    lo, hi = min(r[0] for r in cat[n]), max(r[0] for r in cat[n])
    q = [x for x in T if unix(lo[:10] + 'T00:00:00') <= x[1] <= unix(hi[:10] + 'T00:00:00')]
    done = {r[0] for r in cat[n]}
    tt = np.array(sorted(x[1] for x in q))
    m = 0
    for t0, d in pool.get(n, []):
        u = unix(t0); i = np.searchsorted(tt, u + 5)
        if t0 not in done and i and u - tt[i - 1] <= 60:           # from 5 s before to 60 s after a trigger
            add(n, 'pool', '', t0, d); m += 1
    if not n.startswith('GRID'):
        G = [x for x in q if x[2] == 'GRB']; R = [x for x in q if x[2] == 'SGR']
        k = [G[i] for i in rng.permutation(len(G))[:100 if n in ('GBM', 'SVOM') else 60]] + [R[i] for i in rng.permutation(len(R))[:40 if n in ('GBM', 'SVOM') else 20]]
        for a, u, y in k:
            b = D.datetime.fromtimestamp(u, D.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%f')
            for o in np.arange(-4, 20.01, .5):
                add(n, 'scan', f'{a} {y} {o:+.1f}', iso(b, float(o)), '0.0003')
    print(n, 'catalogue', len(cat[n]), 'with lightning or published', sum(bool(r[2]) for r in cat[n]), 'GRB/SGR triggers in the period', len(q), 'pool in triggers', m)
with open(out, 'w', newline='') as f:
    w = csv.writer(f); w.writerow('inst kind name start dur'.split()); w.writerows(rows)
print(len(rows))
