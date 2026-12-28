"""Fraction of real TGFs in a sample from its GLM association: excess(sample) / excess(TGFs with a WWLLN stroke).

    python glm_purity.py glm_assoc.csv

Reference: candidates of HXMT and SVOM with a WWLLN stroke and WWLLN chance < 0.01, f_a at or below the direct threshold, view <= 45 deg, computed
separately for day and night and weighted to the day/night mix of the sample. The reference TGFs have strokes strong enough
for WWLLN, so their GLM efficiency is an upper limit for all TGFs and the ratio is a lower limit of the purity (and can
exceed 1 by fluctuation). Errors: bootstrap over candidates.
"""
import sys
import numpy as np, pandas as pd

rng = np.random.default_rng(2612)


def ex(d, k):
    f, p = d[f'glm_{k}'].mean(), d[f'glm_{k}_p'].mean()
    return (f - p) / (1 - p)


def purity(s, ref, k):
    w = s.day.mean()
    e = w * (ex(ref[ref.day], k) if w > 0 else 0) + (1 - w) * (ex(ref[~ref.day], k) if w < 1 else 0)
    return ex(s, k) / e


def line(lab, s, ref):
    r = [f'{lab:52s} {len(s):4d}']
    for k in ('onset', 'group'):
        b = [purity(s.sample(frac=1, replace=True, random_state=rng), ref.sample(frac=1, replace=True, random_state=rng), k) for _ in range(300)]
        r.append(f'{k} {s["glm_" + k].mean():.3f} ({s["glm_" + k + "_p"].mean():.3f}) {purity(s, ref, k):.3f} +- {np.std(b):.3f}')
    print(' | '.join(r), flush=True)


a = pd.read_csv(sys.argv[1], low_memory=False)
a = a[(a.glm_view_deg <= 45) & (a.glm_n_ctl > 0)]; a['day'] = a.sun_el > 0
thr = np.where(a.inst == 'SVOM', 1e-3, 1e-5)
c = a[a['sample'].isin(['truth', 'rest'])]; ct = thr[a['sample'].isin(['truth', 'rest'])]
ref = c[(c.ww_assoc == 1) & (c.ww_p < 0.01) & (c.fa <= ct) & c.inst.isin(['HXMT', 'SVOM'])]
print('reference', len(ref), 'day', ref.day.sum(), {k: [round(ex(x, k), 3) for x in (ref[ref.day], ref[~ref.day])] for k in ('onset', 'group')})
print('sample, n | level observed (chance) ratio to the reference')
d = c[(c.set == 'cat') & (c.fa <= ct)]
for i in ('HXMT', 'SVOM'):
    x = d[d.inst == i]
    line(f'{i} catalog f_a only, before 2025', x[x.t < '2025'], ref); line(f'{i} catalog f_a only, from 2025', x[x.t >= '2025'], ref)
    y = x[(x.t < '2025') & (x.ww_assoc == 0) & (x.ww_cov == 1)]; line(f'{i} catalog f_a only, before 2025, no WWLLN stroke', y, ref)
for i in ('GECAM-A', 'GECAM-B', 'GECAM-C'):
    line(f'{i} S1-S5 selection', c[c.inst == i], ref)
h = d[d.inst == 'HXMT']
for lo, hi in ((0, 1e-20), (1e-20, 1e-12), (1e-12, 1e-8), (1e-8, 1e-5)):
    for w, y in (('all', h), ('no WWLLN stroke, before 2025', h[(h.ww_assoc == 0) & (h.t < '2025')]), ('from 2025', h[h.t >= '2025'])):
        line(f'HXMT f_a {lo:g}..{hi:g} {w}', y[(y.fa > lo) & (y.fa <= hi)], ref)
q = a[a['sample'] == 'pool']
if 'bin' not in q:
    sys.exit()
E = ['1e-7..1e-5', '1e-5..1e-4', '1e-4..1e-3', '1e-3..1e-2', '1e-2..0.1', '0.1..1', '1..3.2', '3.2..10', '10..20']
for (i, b), x in q.groupby(['inst', 'bin']):
    line(f'{i} pool f_a {E[int(b)]}', x, ref)
