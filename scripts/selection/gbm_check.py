"""GBM p_tgf fitted before 2016-08, tested on the later years.    python gbm_check.py POOL_DIR [GLM_ASSOC_CSV] [SPLIT_DATE]

The rule was written before the pool was seen (selection.md, section 4.6). "p>=0.9 usable" needs T1-T5 passed and
T6 not failed, all on the later years with the parameters of the earlier ones; otherwise fa<=1e-3 is kept.
A test without enough candidates to pass counts as not passed (T6: as no opinion).
  T1 0.90<=p<0.99:  TGF share from lightning - mean p >= -0.05, with an error <= 0.04
  T2 reliability, 0.02<=p<0.99: chi2 probability >= 0.01
  T3 p>=0.9: background counted without lightning nearby, estimate + 1.645 sigma <= 3 % of the selection
  T4 p>=0.9 and fa>1e-3 (what the rule adds): TGF share >= 0.85, 95 % lower limit >= 0.75
  T5 N(p>=0.9): refit on the later years, and fit range fa_max/10, both within 5 %
  T6 GLM, p>=0.9 and fa>1e-3, by night: share relative to fa<=1e-8 not more than 2 sigma below mean p
"""
import csv, sys
import numpy as np
from scipy.stats import chi2
from extract_pools import unix
from purity import F, lightning_fraction
from run_all import CFG, PBINS, Lightning, calibrate, load

args = [a for a in sys.argv[1:] if not a.startswith('20')]
split = ([a for a in sys.argv[1:] if a.startswith('20')] or ['2016-08-01'])[0]
pools, glm = args[0], args[1] if len(args) > 1 else None
c, d = load(pools, 'gbm_full')
late = d['t'] >= unix(split + 'T00:00:00')
C, R = calibrate(c, d, ~late), calibrate(c, d, late)
print(f'fit {(~late).sum()} candidates before {split}, test {late.sum()} after')
for k, (a, b, ea, eb) in enumerate(zip(C.par, R.par, C.errors(), R.errors())):
    print(f'  group {k}: beta1 {a[1]:.3f}±{ea[1]:.3f} / {b[1]:.3f}±{eb[1]:.3f}  beta2 {a[3]:.4f}±{ea[3]:.4f} / {b[3]:.4f}±{eb[3]:.4f}  gate p=0.9 {C.fa_gate(.9)[k]:.1e} / {R.fa_gate(.9)[k]:.1e}'
          f'  GOF p {C.gof(*(x[~late] for x in d["X"]), k, np.r_[np.arange(0, 26, 1.5), 60, 100, 170, 710])[2]:.3f}')
e = {k: (v[late] if isinstance(v, np.ndarray) and len(v) == len(late) else v) for k, v in d.items()}
e['X'] = tuple(x[late] for x in d['X'])
L, p, fa, cov = Lightning(c, e), C.p(*e['X']), e['fa'], e['cover']
A = p >= .9


def lower95(m):
    n, lnl = L.counts(m), None
    lnl = np.log(np.maximum(np.outer(F, L.s) + np.outer(1 - F, L.background(m, 1 - p)), 1e-9)) @ n
    return F[lnl >= lnl.max() - 1.645 ** 2 / 2][0]


ok = {}
print('background per fa bin, later years: N, model, counted')
for lo, hi in ((0, 1e-8), (1e-8, 1e-5), (1e-5, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, .1), (.1, 1), (1, 20)):
    m = cov & (fa > lo) & (fa <= hi)
    if m.any():
        z = L.contamination(m, p); print(f'  {lo:.0e}-{hi:.0e} {m.sum():6d} {(1 - p[m]).sum():8.1f} {z[0]:8.1f} ± {z[1]:.1f}')
m = cov & (p >= .9) & (p < .99)
f = L.fraction(m, p); err = (f[2] - f[1]) / 2
ok['T1'] = f[0] - p[m].mean() >= -.05 and err <= .04
print(f'T1 N {m.sum()} predicted {p[m].mean():.3f} lightning {f[0]:.3f} ± {err:.3f}')
x = n = 0
for lo, hi in zip(PBINS, PBINS[1:]):
    m = cov & (p >= lo) & (p < hi)
    if m.sum() >= 5:
        f = L.fraction(m, p); use = lo >= .02 and lo < .99; x += f[3] * use; n += use
        print(f'   p {lo}-{hi} N {m.sum():5d} predicted {p[m].mean():.3f} lightning {f[0]:.3f} [{f[1]:.3f}, {f[2]:.3f}] 2dlnL {f[3]:.1f}')
ok['T2'] = chi2.sf(x, n) >= .01
print(f'T2 chi2 {x:.1f}/{n} probability {chi2.sf(x, n):.3f}')
m = cov & A; z = L.contamination(m, p); mod = (1 - p[m]).sum()
ok['T3'] = (z[0] + 1.645 * z[1]) / m.sum() <= .03
print(f'T3 N {m.sum()} model {mod:.1f} counted {z[0]:.1f} ± {z[1]:.1f}, share {z[0] / m.sum():.4f}, upper {(z[0] + 1.645 * z[1]) / m.sum():.4f}; beyond the model {(z[0] - mod) / z[1]:.1f} sigma')
m = cov & A & (fa > 1e-3)
if m.any():
    f = L.fraction(m, p); ok['T4'] = f[0] >= .85 and lower95(m) >= .75
    print(f'T4 N {m.sum()} predicted {p[m].mean():.3f} lightning {f[0]:.3f} [{f[1]:.3f}, {f[2]:.3f}], 95% lower {lower95(m):.3f}, associated {e["assoc"][m].sum()}')
q = R.p(*e['X']); y = d['fa'] <= c['fa_max'] / 10
D = calibrate(c, d, ~late & y, fa_max=c['fa_max'] / 10); w = np.where(fa <= c['fa_max'] / 10, D.p(*e['X']), 0)
ns = [(k >= .9).sum() for k in (p, q, w)]
ok['T5'] = max(abs(ns[1] / ns[0] - 1), abs(ns[2] / ns[0] - 1)) <= .05
print(f'T5 N(p>=0.9): frozen {ns[0]}, refit {ns[1]}, fa_max/10 {ns[2]};  fa<=1e-3 {(fa <= 1e-3).sum()}: +{(A & (fa > 1e-3)).sum()} -{(~A & (fa <= 1e-3)).sum()}')
ok['T6'] = True
if glm:
    G = {r['start']: r for r in csv.DictReader(open(glm)) if r['inst'].startswith('GBM') and r['glm_cov'] == '1' and float(r['glm_view_deg']) <= 45}
    ts = np.array([unix(k) for k in G]); o = np.argsort(ts); g = [list(G.values())[i] for i in o]; ts = ts[o]
    i = np.array([np.abs(e['t'] - t).argmin() for t in ts]); hit = np.abs(e['t'][i] - ts) < 1e-3
    h, ch, sun = (np.array([float(r[k] or 0) for r in g]) for k in ('glm_group', 'glm_group_p', 'sun_el'))
    for lab, side in (('night', sun < 0), ('day', sun >= 0)):
        def share(m):
            m = m & hit & side; u = (h[m] - ch[m]) / (1 - ch[m].mean()) if m.any() else np.array([np.nan])
            return u.mean(), max(u.std(), .3) / len(u) ** .5, m.sum()
        r = share(fa[i] <= 1e-8)
        for nm, m in (('p>=0.9, fa>1e-3', A[i] & (fa[i] > 1e-3)), ('0.9<=p<0.99', A[i] & (p[i] < .99)), ('0.5-0.9', (p[i] >= .5) & ~A[i]), ('0.02-0.5', (p[i] >= .02) & (p[i] < .5)), ('<0.02', p[i] < .02)):
            v = share(m); s, ds = v[0] / r[0], np.hypot(v[1] / r[0], v[0] * r[1] / r[0] ** 2)
            pm = p[i][m & hit & side].mean() if (m & hit & side).any() else np.nan
            print(f'T6 GLM {lab} {nm}: N {v[2]} predicted {pm:.3f} GLM {s:.3f} ± {ds:.3f} (reference {r[0]:.3f}, {r[2]})')
            if lab == 'night' and nm.startswith('p>=') and s < pm - 2 * ds: ok['T6'] = False
print(ok, '=>', 'p>=0.9 usable' if len(ok) == 6 and all(ok.values()) else 'keep fa<=1e-3')
