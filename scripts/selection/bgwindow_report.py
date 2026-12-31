"""Numbers of selection.md section 11 from the outputs of bgwindow.py.    python bgwindow_report.py OUT_CSV [OUT_CSV ...]"""
import collections, csv, sys
import numpy as np
from scipy.stats import beta

R = {}
for p in sys.argv[1:]:
    for r in csv.DictReader(open(p)):
        if r['verdict'] not in ('nodata', 'error') or (r['inst'], r['kind'], r['name'], r['start']) not in R:
            R[r['inst'], r['kind'], r['name'], r['start']] = r
R = list(R.values())
lim = lambda k, n: beta.ppf(.95, k + 1, n - k) if n > k else 1.0           # 95% one-sided upper limit
for i in sorted({r['inst'] for r in R}):
    q = [r for r in R if r['inst'] == i]
    print(f'\n=== {i}')
    for lab, m in (('catalogue', [r for r in q if r['kind'] == 'cat']), ('  lightning or published', [r for r in q if r['kind'] == 'cat' and r['name']]),
                   ('  published', [r for r in q if r['kind'] == 'cat' and 'pub' in r['name']]), ('control times', [r for r in q if r['kind'] == 'ctrl'])):
        c = collections.Counter(r['verdict'] for r in m)
        n, k = c['ok'] + c['burst'], c['burst']
        if m:
            print(f'{lab:26s} N {len(m):6d}  judged {n:6d}  flagged {k:4d} = {k / max(n, 1):.4f} (95% upper {lim(k, n):.4f})  no verdict {c["none"]}  no data {c["nodata"] + c["error"]}')
    ev = {r['name'].split()[0] for r in q if r['kind'] == 'ctrl' and r['verdict'] == 'burst'}
    ct = [r for r in q if r['kind'] == 'ctrl' and r['verdict'] == 'burst']
    if ct: print('control times flagged belong to', len(ev), 'catalogue events; also with z_old > 5:', sum(float(r['z_old']) > 5 for r in ct))
    for r in q:
        if r['kind'] == 'cat' and r['verdict'] == 'burst':
            print('   flagged', r['start'], 'truth', r['name'] or '-', *(f'{k} {r[k]}' for k in ('z_old', 'sigma', 'fraction', 'share', 'rate')), 'controls flagged', sum(x['name'].startswith(r['start']) for x in ct))
    m = [r for r in q if r['kind'] == 'pool' and r['verdict'] not in ('nodata', 'error')]
    old = [r for r in m if float(r['z_old']) > 5]
    new = [r for r in m if not float(r['z_old']) > 5 and r['verdict'] == 'burst']
    if m: print(f'pool candidates in GRB/SGR triggers: {len(m)}; present rule {len(old)}; only the new one {len(new)}; neither {len(m) - len(old) - len(new)} (no verdict {sum(r["verdict"] == "none" for r in m)})', [r['start'][:19] for r in new])
    b = collections.defaultdict(list)
    for r in q:
        if r['kind'] == 'scan' and r['verdict'] not in ('nodata', 'error'): b[tuple(r['name'].split()[:2])].append(r)
    for k in ('GRB', 'SGR'):
        s = [v for n, v in b.items() if n[1] == k and len(v) > 40 and max(np.nan_to_num(float(r['z_old']), nan=-9) for r in v) > 5]
        if s:
            t = lambda f: sum(f(r) for v in s for r in v)
            o, w = (lambda r: float(r['z_old']) > 5), (lambda r: r['verdict'] == 'burst')
            print(f'{k} seen by the instrument {len(s)} of {sum(n[1] == k for n in b)} with data; moments: present rule {t(o)}, new only {t(lambda r: w(r) and not o(r))}, both {t(lambda r: w(r) and o(r))}; bursts with new-only moments {sum(any(w(r) and not o(r) for r in v) for v in s)}')
