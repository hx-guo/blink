"""Stratified random sample of non-train search candidates in GLM view, for the association rate against f_a.

    python sample_pool.py targets.csv.gz OUT.csv [per_bin]

Strata: instrument x era (before / from 2025, i.e. with / without WWLLN) x log10(f_a) bin; catalog entries are
included in the pool of their bin, so every stratum is an unbiased sample of the candidates. Sub-satellite point
within 45 deg of a GOES sub-satellite point that had data that day. Fixed seed.
"""
import sys
import numpy as np, pandas as pd

SLOT = {16: (-75.2, '2018-02-13', '2025-04-08'), 17: (-137.2, '2018-12-01', '2023-01-11'), 18: (-137.0, '2022-09-19', '2100'), 19: (-75.2, '2025-01-15', '2100')}
EDGES = [-7, -5, -4, -3, -2, -1, 0, 0.5, 1, np.log10(20)]


def main():
    t = pd.read_csv(sys.argv[1], low_memory=False)
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    t = t[t.inst.isin(['HXMT', 'SVOM']) & (t.train == 0)]
    v = np.zeros(len(t), bool)
    for lon, a, b in SLOT.values():
        c = np.cos(np.radians(t.lat)) * np.cos(np.radians(t.lon - lon))
        v |= (c > np.cos(np.radians(45))) & (t.t.str[:10] >= a) & (t.t.str[:10] <= b)
    t = t[v].copy()
    t['bin'] = pd.cut(np.log10(t.fa.clip(1e-300)), EDGES, labels=False)
    t['era'] = np.where(t.t < '2025', 'pre2025', '2025on')
    g = t.dropna(subset=['bin']).groupby(['inst', 'era', 'bin'])
    s = g.sample(frac=1, random_state=2612).groupby(['inst', 'era', 'bin']).head(n)
    s = s.merge(g.size().rename('n_stratum').reset_index(), on=['inst', 'era', 'bin'])
    s.sample(frac=1, random_state=1).to_csv(sys.argv[2], index=False)
    print(pd.concat([g.size(), s.groupby(['inst', 'era', 'bin']).size()], axis=1, keys=['all', 'sampled']).unstack('bin').to_string())
    print(len(s))


if __name__ == '__main__':
    main()
