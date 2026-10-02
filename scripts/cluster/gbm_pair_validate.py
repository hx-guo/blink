"""Overflow-pair criterion: three-step validation on the truth period.
args: ours.csv feat2.csv ww.csv cat.csv"""
import csv, sys
import numpy as np

ours, feat, ww, catf = sys.argv[1:5]
o = {r['start']: r for r in csv.DictReader(open(ours))}
F = list(csv.DictReader(open(feat)))
W = {r['start']: r for r in csv.DictReader(open(ww))}


def f(r, k):
    try:
        return float(r[k])
    except Exception:
        return np.nan


fa = np.array([f(r, 'fa') for r in F])
ic = np.array([o[r['start']]['in_cat'] == '1' for r in F])
A = np.array([int(W[r['start']]['assoc']) for r in F])
S = np.array([int(W[r['start']]['assoc_p300']) + int(W[r['start']]['assoc_m300']) for r in F]) / 2.0
pdt = np.array([f(r, 'pair_dt_us') for r in F])        # t0 - last pair time (us); negative = pair inside bin
np10 = np.array([f(r, 'n_pair10') for r in F])
prate = np.array([f(r, 'pair_rate') for r in F])
bin_us = np.array([f(r, 'bin_us') for r in F])
cnt = np.array([f(r, 'count') for r in F])
sig = fa <= 1e-5
G = {'CAT': sig & ic, 'EXTRA': sig & ~ic, 'NEG': (fa > 1e-3) & (fa <= 1), 'BG': fa > 1}
print('pair rate per s p10/50/90:', np.nanpercentile(prate, [10, 50, 90]))
print('fraction with a pair in [t0-L, t1]:')
for L in [20, 50, 100, 200, 500, 1000, 3000, 10000]:
    has = np.isfinite(pdt) & (pdt <= L)
    exp = prate * (L * 1e-6 + bin_us * 1e-6)
    print('  L=%5d us ' % L + '  '.join('%s %.3f(chance %.4f)' % (k, has[m].mean(), np.nanmean(exp[m])) for k, m in G.items()))
# where do pairs sit relative to the bin, for extras vs CAT
for k in ['CAT', 'EXTRA', 'NEG', 'BG']:
    v = pdt[G[k] & np.isfinite(pdt)]
    print(k, 'pair_dt (us) percentiles 5/25/50/75/95:', np.round(np.percentile(v, [5, 25, 50, 75, 95]), 1) if len(v) else '-',
          'n with pair<=10ms', len(v))

L = float(sys.argv[5]) if len(sys.argv) > 5 else 1000
has = np.isfinite(pdt) & (pdt <= L)


def rep(lab, m):
    n = m.sum()
    print('%-30s n=%5d assoc %4d (%5.2f%%) chance %5.1f' % (lab, n, A[m].sum(), 100 * A[m].mean() if n else 0, S[m].sum()))


print('--- criterion: overflow pair in [t0-%g us, t1] ---' % L)
for k, m in G.items():
    rep(k + ' & pair', m & has)
    rep(k + ' & no pair', m & ~has)

# truth by brightness (catalogue counts) — bright-end margin
cat = {r['id']: r for r in csv.DictReader(open(catf))}
crow = {}
for r in F:
    cid = o[r['start']].get('cat_id', '')
    if cid:
        crow[r['start']] = cat[cid]
print('--- catalogue-matched candidates (any fa) by catalogue BGO counts: pair fraction ---')
tot = np.array([float(crow[r['start']]['b0']) + float(crow[r['start']]['b1']) if r['start'] in crow else np.nan for r in F])
mm = np.isfinite(tot)
for lo, hi in [(0, 15), (15, 20), (20, 30), (30, 50), (50, 100), (100, 1e9)]:
    m = mm & (tot >= lo) & (tot < hi)
    print('  BGO %4g-%-6g n=%5d pair %.3f  chance %.4f' % (lo, hi, m.sum(), has[m].mean(), np.nanmean((prate * (L + bin_us) * 1e-6)[m])))
b = mm & (tot >= 100)
print('  brightest (BGO>=100) with pair:', [(F[i]['start'], tot[i], pdt[i]) for i in np.where(b & has)[0]])
