"""GBM targets for glm_fetch.py: every candidate in GLM view with f_a <= FULL, a random sample above it.

    python gbm_targets.py pool.csv.gz OUT.csv [per_stratum]

View <= 45 deg. Above FULL the strata are the f_a bins (0.1 1 3.2 10 20); n_stratum = candidates of the stratum in view, trains and
vetoed candidates included (they are flagged in the pool of the search, not here). n_stratum = number taken where all are taken.
"""
import sys
import numpy as np, pandas as pd
from make_targets import peak
from sample_pool import SLOT

FULL, EDGES = 0.1, [0.1, 1, 10 ** 0.5, 10, 20]


def main():
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    t = pd.read_csv(sys.argv[1]); t['t'] = peak(t); t['lon'] = (t.lon + 180) % 360 - 180
    day = t.t.dt.strftime('%Y-%m-%d'); v = np.zeros(len(t), bool)
    for lon, a, b in SLOT.values():
        v |= (np.cos(np.radians(t.lat)) * np.cos(np.radians(t.lon - lon)) >= np.cos(np.radians(45))) & (day >= a) & (day <= b)
    t = t[v & (t.fa <= 20)].reset_index(drop=True)
    t['bin'] = np.where(t.fa <= FULL, 0, pd.cut(t.fa, EDGES, labels=False) + 1)
    s = t.sample(frac=1, random_state=2612); s = pd.concat([s[s.bin == 0], s[s.bin > 0].groupby('bin').head(n)])
    s['n_stratum'] = s.bin.map(t.groupby('bin').size())
    s = s.sort_values('start').assign(inst='GBM', set='pool', ww_cov=1, ww_assoc=0, ww_p=np.nan, stroke_t='', stroke_lat=np.nan, stroke_lon=np.nan, train=0)
    s['id'] = np.arange(len(s)) + 10_000_000; s['t'] = s.t.dt.strftime('%Y-%m-%dT%H:%M:%S.%f')
    s.to_csv(sys.argv[2], index=False)
    print(pd.concat([t.groupby('bin').size(), s.groupby('bin').size()], axis=1, keys=['in view', 'taken']))


if __name__ == '__main__':
    main()
