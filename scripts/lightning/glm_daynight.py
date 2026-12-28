"""Chance-corrected GLM group association by f_a, day and night apart (view <= 45 deg).

    python glm_daynight.py glm_assoc.csv

Rows: catalog (truth + rest, selected by f_a alone) and the random pool sample. No reference is divided out.
"""
import sys
import numpy as np, pandas as pd
from glm_assoc import excess

a = pd.read_csv(sys.argv[1], low_memory=False)
a = a[(a.glm_view_deg <= 45) & (a.glm_n_ctl > 0)]
cat = a['sample'].isin(['truth', 'rest']) & (a.set == 'cat') & (a.fa <= np.where(a.inst == 'SVOM', 1e-3, 1e-5))
for lab, d, E in (('catalog', a[cat], [0, 1e-20, 1e-12, 1e-8, 1e-7, 1e-5, 1e-3]),
                  ('pool', a[a['sample'] == 'pool'], [1e-7, 1e-5, 1e-4, 1e-3, 1e-2, .1, 1, 10 ** .5, 10, 20])):
    for i in ('HXMT', 'SVOM'):
        for lo, hi in zip(E[:-1], E[1:]):
            x = d[(d.inst == i) & (d.fa > lo) & (d.fa <= hi)]
            if len(x):
                r = [excess(x[(x.sun_el > 0) == k], 'group') for k in (True, False)]
                print(f'{lab:8s}{i} {lo:7.1e}..{hi:7.1e}  day {r[0][0]:4d} {r[0][3]:.2f} +- {r[0][4]:.2f}   night {r[1][0]:4d} {r[1][3]:.2f} +- {r[1][4]:.2f}')
