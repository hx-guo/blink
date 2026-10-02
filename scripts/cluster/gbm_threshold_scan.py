"""Threshold scan with and without the overflow-pair veto.  Purity from WWLLN:
real = (assoc - shifted chance) / r_true, r_true = association rate of catalogue-matched
significant candidates; binomial errors on assoc propagated.
args: ours feat2 ww reach [L_us]"""
import csv, sys
import numpy as np

ours, feat, ww, reach = sys.argv[1:5]
reach = int(reach)
L = float(sys.argv[5]) if len(sys.argv) > 5 else 1000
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
tr = np.array([int(W[r['start']]['is_train']) for r in F])
pdt = np.array([f(r, 'pair_dt_us') for r in F])
pair = np.isfinite(pdt) & (pdt <= L)
ref = (fa <= 1e-5) & ic & ~pair
r_true = A[ref].mean()
print('r_true = %.4f (n=%d)' % (r_true, ref.sum()))
print('%-8s %-6s %6s %6s %7s %6s %7s %14s %14s %7s' % ('fa<=', 'veto', 'N', 'inCat', 'compl', 'assoc', 'chance', 'est_real', 'purity', 'catfrac'))
for T in [1e-12, 1e-9, 1e-7, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]:
    for lab, keep in [('none', np.ones(len(F), bool)), ('pair', ~pair)]:
        m = (fa <= T) & keep
        a, c = A[m].sum(), S[m].sum()
        est = (a - c) / r_true
        err = np.sqrt(a) / r_true
        print('%-8g %-6s %6d %6d %6.1f%% %6d %7.1f %7.0f+-%-5.0f %6.3f+-%-5.3f %7.3f' % (
            T, lab, m.sum(), (m & ic).sum(), 100 * (m & ic).sum() / reach, a, c, est, err,
            est / m.sum(), err / m.sum(), (m & ic).sum() / m.sum()))
# marginal bands with veto
print('--- marginal bands, veto applied ---')
edges = [0, 1e-12, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 20]
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (fa > lo) & (fa <= hi) & ~pair
    a, c = A[m].sum(), S[m].sum()
    print('(%g,%g] n=%5d inCat=%5d assoc=%4d chance=%5.1f purity=%.2f+-%.2f catfrac=%.2f' % (
        lo, hi, m.sum(), (m & ic).sum(), a, c, (a - c) / r_true / m.sum(), np.sqrt(a) / r_true / m.sum(), (m & ic).sum() / m.sum()))
print('train-flagged: n=%d, with pair %d, assoc %d' % (tr.sum(), (tr & pair).sum(), A[tr == 1].sum()))
