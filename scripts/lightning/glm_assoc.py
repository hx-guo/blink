"""Association of candidates with GLM lightning: per-candidate table and rates with their chance level.

    python glm_assoc.py OUT.csv TARGETS.csv TRIALS.npz [TARGETS.csv TRIALS.npz ...]

Two levels, both within MAX_KM of the sub-satellite point (times are group time minus source time, see glm_trials.py):
  onset  a GLM flash whose first event is ONSET[0] .. ONSET[1] ms after the burst
  group  any GLM group GROUP[0] .. GROUP[1] ms after the burst (also inside a flash that had already begun)
A candidate is associated if any satellite in view sees it. The chance probability of a candidate is the fraction of its own
time-shifted trials within +-5 min (same storm, same position) that are associated by the same rule.
The windows were set on the even half of the dates of the HXMT/SVOM TGFs with a WWLLN stroke (glm_window.py fit): the
onset window is widened from the peak while a bin holds more than twice its chance count, the group window while the newly
associated trials exceed those expected by chance. The odd half is the test sample.
The WWLLN fields are kept apart. glm_cov = 0 means no GLM data at that time and place, not "no lightning".
"""
import sys
import numpy as np, pandas as pd
from glm_window import load, half, KEY

ONSET, GROUP, MAX_KM = (-6.0, 10.0), (-4.0, 10.0), 800.0
SLOT = {16: -75.2, 17: -137.2, 18: -137.0, 19: -75.2}


def sun_elevation(t, lat, lon):
    t = pd.to_datetime(t); d = (t - pd.Timestamp('2000-01-01T12:00')).dt.total_seconds() / 86400
    g = np.radians(357.529 + 0.98560028 * d); q = 280.459 + 0.98564736 * d
    l = np.radians(q + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)); e = np.radians(23.439)
    dec = np.arcsin(np.sin(e) * np.sin(l)); ra = np.degrees(np.arctan2(np.cos(e) * np.sin(l), np.cos(l)))
    h = np.radians(280.46062 + 360.98564737 * d + lon - ra); p = np.radians(lat)
    return np.degrees(np.arcsin(np.sin(p) * np.sin(dec) + np.cos(p) * np.cos(dec) * np.cos(h)))


def table(T, V, G, F):
    out = T.set_index('id').copy()
    ang = {s: np.degrees(np.arccos(np.cos(np.radians(out.lat)) * np.cos(np.radians(out.lon - l)))) for s, l in SLOT.items()}
    v0 = V[V.block == 0].drop_duplicates(['id', 'sat'])
    v0 = v0.assign(ang=[ang[s][i] for s, i in zip(v0.sat, v0.id)])
    out['glm_cov'] = out.index.isin(v0.id).astype(int)
    out['glm_sats'] = v0.sort_values('ang').groupby('id').sat.agg(lambda x: '+'.join(f'G{s}' for s in x))
    out['glm_view_deg'] = v0.groupby('id').ang.min().round(1)
    ctl = V[(V.block != 0) & (V.block.abs() < 86400)][KEY].drop_duplicates()
    out['glm_n_ctl'] = ctl.groupby('id').size()
    for name, X, col, w in (('onset', F, 't0', ONSET), ('group', G, 'dt', GROUP)):
        m = X[(X[col] >= w[0]) & (X[col] <= w[1]) & (X.d <= MAX_KM)]
        on = m[m.block == 0]; on = on.loc[on.groupby('id').energy.idxmax()].set_index('id') if len(on) else on.set_index('id')
        out[f'glm_{name}'] = out.index.isin(on.index).astype(int)
        out[f'glm_{name}_dt_ms'] = on[col].round(2); out[f'glm_{name}_km'] = on.d.round(1)
        if name == 'group':
            out['glm_group_stroke_km'] = on.ds.round(1)
        h = m[(m.block != 0) & (m.block.abs() < 86400)][KEY].drop_duplicates().groupby('id').size()
        out[f'glm_{name}_p'] = (h.reindex(out.index).fillna(0) / out.glm_n_ctl).round(5)
    out['sun_el'] = sun_elevation(out.t, out.lat, out.lon).round(1)
    return out.reset_index()


def excess(d, name):
    """n, observed fraction, chance, excess (f - p) / (1 - p) and its error."""
    n = len(d)
    if not n:
        return n, np.nan, np.nan, np.nan, np.nan
    f, p = d[f'glm_{name}'].mean(), d[f'glm_{name}_p'].mean()
    s = np.sqrt(max(f * (1 - f), 1 / n) / n)
    return n, f, p, (f - p) / (1 - p), s / (1 - p)


def show(d, by, title):
    print(f'\n{title}\n{"":44s}    n | onset obs chance excess        | group obs chance excess')
    for k, x in d.groupby(by):
        a, b = excess(x, 'onset'), excess(x, 'group')
        print(f'{str(k):44s} {a[0]:4d} | {a[1]:.3f} {a[2]:.4f} {a[3]:.3f} +- {a[4]:.3f} | {b[1]:.3f} {b[2]:.4f} {b[3]:.3f} +- {b[4]:.3f}')


def main():
    r = []
    for t, z in zip(sys.argv[2::2], sys.argv[3::2]):
        T = pd.read_csv(t, low_memory=False); r.append(table(T, *load(z)).assign(sample=t.split('/')[-1][2:-4]))
        print(t, len(T), 'with GLM data', r[-1].glm_cov.sum())
    a = pd.concat(r, ignore_index=True); a = a[a.glm_cov == 1]
    a.to_csv(sys.argv[1], index=False)
    a['era'] = np.where(a.t < '2025', 'pre2025', '2025on'); a['full'] = np.where(a.glm_view_deg <= 45, 'view<=45', 'view>45')
    a['ww'] = np.where(a.ww_cov == 0, 'no WWLLN', np.where(a.ww_assoc == 1, 'WWLLN yes', 'WWLLN not'))
    a['direct'] = np.where(a.inst.str.startswith('HXMT'), a.fa <= 1e-5, a.fa <= 1e-3)
    c = a[a['sample'].isin(['truth', 'rest'])]
    show(c, ['inst', 'set', 'era', 'ww', 'full'], 'catalogs')
    c = c[(c.full == 'view<=45') & (c.set == 'cat')]
    show(c[c.direct], ['inst', 'era', 'ww'], 'catalogs, view <= 45 deg, selected by f_a alone')
    show(c[c.direct], ['inst', 'era'], 'the same, WWLLN yes and not together')
    c = c.assign(day=np.where(c.sun_el > 0, 'day', 'night'), view=pd.cut(c.glm_view_deg, [0, 15, 25, 35, 45]), slot=np.where(c.glm_sats.str.contains('16|19'), np.where(c.glm_sats.str.contains('17|18'), 'both', 'east'), 'west'))
    t = c[(c.inst == 'HXMT') & (c.ww_assoc == 1)]
    show(t, np.where(half(t.t) == 0, 'fit', 'test'), 'HXMT with a WWLLN stroke, fit and test halves')
    show(t, [t.ww_p > 0.01, t.fa <= 1e-5], 'HXMT with a WWLLN stroke, by (WWLLN chance > 0.01, f_a <= 1e-5)')
    for k in ('day', 'view', 'slot'):
        show(t, k, f'HXMT with a WWLLN stroke, by {k}')
    show(c[(c.inst == 'HXMT') & c.direct], ['era', 'day'], 'HXMT f_a <= 1e-5 by era and day/night')
    show(c[(c.inst == 'HXMT') & c.direct], ['era', 'slot'], 'HXMT f_a <= 1e-5 by era and slot')
    show(c[(c.inst == 'HXMT') & c.direct], [c.t.str[:4]], 'HXMT f_a <= 1e-5 by year')
    q = a[a['sample'] == 'pool']
    if len(q):
        show(q, ['inst', 'era', 'bin'], 'pool sample by log10 f_a bin (edges -7 -5 -4 -3 -2 -1 0 0.5 1 1.3)')


if __name__ == '__main__':
    main()
