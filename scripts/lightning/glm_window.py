"""Time and distance distributions of GLM groups and flash onsets around TGFs with a WWLLN stroke; choice of the window.

    python glm_window.py TARGETS.csv TRIALS.npz [fit|test|all]

Fit and test samples are the even and odd halves of the dates (md5 of the date), so one storm is never in both.
Prints, per bin of dt: number of on-source trials with at least one group (flash onset) in the bin, the number expected
from the time-shifted trials within +-5 min (same storm), and the same from +-1 d.
"""
import hashlib, sys
import numpy as np, pandas as pd

KEY = ['id', 'block', 'k']


def load(fn):
    z = np.load(fn)
    return [pd.DataFrame({k[len(n) + 1:]: z[k] for k in z.files if k.startswith(n + '_')}) for n in ('view', 'groups', 'flashes')]


def half(t):
    return t.str[:10].map(lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 2)


def rates(V, sel):
    """Fraction of on-source, same-storm and +-1 d trials in `sel`; each target has the same weight in the controls."""
    tr = V[KEY].drop_duplicates(); hit = sel[KEY].drop_duplicates().assign(h=1)
    m = tr.merge(hit, on=KEY, how='left').fillna({'h': 0})
    on = m[m.block == 0]
    st = m[(m.block != 0) & (m.block.abs() < 86400)].groupby('id').h.mean(); dy = m[m.block.abs() == 86400].groupby('id').h.mean()
    return on.set_index('id').h, st, dy


def main():
    T = pd.read_csv(sys.argv[1], low_memory=False); V, G, F = load(sys.argv[2])
    w = sys.argv[3] if len(sys.argv) > 3 else 'fit'
    if w != 'all':
        ids = T.id[half(T.t) == (0 if w == 'fit' else 1)]
        V, G, F = (x[x.id.isin(ids)] for x in (V, G, F))
    n = V[V.block == 0].id.nunique(); print(w, 'targets with data', n)
    G = G[G.d <= 800]; F = F[F.d <= 800]

    def prof(X, col, edges, name):
        print(name); print('    dt(ms)      on   storm    1d')
        for a, b in zip(edges[:-1], edges[1:]):
            on, st, dy = rates(V, X[(X[col] >= a) & (X[col] < b)])
            print(f'{a:6.1f}..{b:6.1f} {int(on.sum()):5d} {st.mean() * n:7.1f} {dy.mean() * n:6.1f}')
    prof(G, 'dt', np.r_[-40, -30, -20, -15, -10, -8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 40, 60], 'any group')
    prof(F, 't0', np.r_[-1000, -700, -500, -300, -200, -100, -50, -30, -20, -15, -10, -8, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 50, 100, 200, 300], 'flash onset (first event)')
    c = G[(G.block == 0) & G.dt.between(-3, 8)]; c = c.loc[c.groupby('id').energy.idxmax()]; c = c[c.ds.notna()]
    print('brightest group in -3..8 ms: distance to the WWLLN stroke (km), quantiles 10 50 68 90 95:',
          np.round(c.ds.quantile([.1, .5, .68, .9, .95]).values, 1), 'fraction < 50 km', round((c.ds < 50).mean(), 3), 'n', len(c))
    s = G[(G.block == 0) & (G.ds < 50)]
    print('groups within 50 km of the stroke: first in -10..40 ms, dt quantiles 5 16 50 84 95:',
          np.round(s[s.dt.between(-10, 40)].groupby('id').dt.min().quantile([.05, .16, .5, .84, .95]).values, 2), 'n', s[s.dt.between(-10, 40)].id.nunique())
    print('window table: on, same storm, 1 d')
    for lab, X, col in (('group', G, 'dt'), ('onset', F, 't0')):
        for a, b in ((-2, 6), (-3, 8), (-4, 10), (-5, 12), (-5, 20), (-10, 10), (-20, 20), (-50, 50), (-200, 50)):
            for D in (800, 400):
                on, st, dy = rates(V, X[(X[col] >= a) & (X[col] <= b) & (X.d <= D)])
                print(f'{lab} {a:5d}..{b:3d} ms {D} km  {on.mean():.3f} +- {np.sqrt(on.mean() * (1 - on.mean()) / n):.3f}  {st.mean():.4f}  {dy.mean():.4f}')


if __name__ == '__main__':
    main()
