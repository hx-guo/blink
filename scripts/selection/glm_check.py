"""p_tgf against GOES GLM lightning.    python glm_check.py POOL_DIR GLM_ASSOC_CSV

GLM is not used in the fit. TGF share of a sample = (group association - chance) / the same for
fa <= 1e-8 of the instrument, night and day apart, each sampled candidate weighted by stratum size / sampled.
"""
import collections, csv, sys
import numpy as np
from extract_pools import unix
from run_all import calibrate, load

pools, path = sys.argv[1:3]
R = list(csv.DictReader(open(path)))
print('sets', collections.Counter((r['inst'], r['set'], r['sample']) for r in R))
rng = np.random.default_rng(1)
for inst, name in (('HXMT', 'hxmt'), ('SVOM', 'svom')):
    c, d = load(pools, name)
    C = calibrate(c, d)
    t, dur = d['t'], d['dur']
    if name == 'svom':
        r = np.load(f'{pools}/svom_v10.npz')
        t, dur = r['t'], r['dur']
    if name == 'hxmt':
        e = np.load(f'{pools}/hxmt_rt.npz')
        t, dur = np.r_[t, e['t']], np.r_[dur, e['dur']]
    o = np.argsort(t); t, dur = t[o], dur[o]
    q = [r for r in R if r['inst'] == inst and r['glm_cov'] == '1' and r['train'] == '0' and r['bin'] != '' and float(r['glm_view_deg']) <= 45]
    ts = np.array([unix(r['start']) for r in q])
    i = np.clip(np.searchsorted(t, ts), 1, len(t) - 1)
    i -= (ts - t[i - 1]) < (t[i] - ts)
    ok = np.abs(t[i] - ts) < 2e-3          # SVOM: sampled from v9a; reprocessed days have slightly other starts
    if name == 'svom':                     # fa of v10; bursts out
        fa0, veto = np.load(f'{pools}/svom_v10.npz')['fa'][i], np.load(f'{pools}/svom_v10.npz')['veto'][i]
        ok &= ~veto
    g = lambda k: np.array([float(r[k] or 0) for r in q])
    fa = fa0 if name == 'svom' else g('fa')
    p = C.p(fa, dur[i], g('lat'))
    x, ch = g('glm_group'), g('glm_group_p')
    key = [(r['era'], r['bin']) for r in q]
    n = collections.Counter(key)
    w = np.array([float(r['n_stratum']) / n[k] for r, k in zip(q, key)])
    night = g('sun_el') < 0
    print(f'{inst}: {len(q)} sampled, matched {ok.sum()}')
    # reference: every catalogue candidate in view with fa <= 1e-8, same side of the terminator.
    # By day GLM misses more of the weaker events even at p ~ 1, so only the night row tests p.
    z = {r['start']: r for r in R if r['inst'] == inst and r['set'] == 'cat' and r['glm_cov'] == '1' and r['train'] == '0'
         and float(r['fa']) <= 1e-8 and float(r['glm_view_deg']) <= 45}.values()
    for label, side in (('night', night), ('day', ~night)):
        v = [r for r in z if (float(r['sun_el']) < 0) == (label == 'night')]
        a, b = (np.array([float(r[k] or 0) for r in v]) for k in ('glm_group', 'glm_group_p'))
        u = (a - b) / (1 - b.mean())
        ref, dref = u.mean(), u.std() / len(u) ** .5
        s = ok & side
        out, chi = [], 0
        for lo, hi in ((0, .02), (.02, .1), (.1, .3), (.3, .6), (.6, .9), (.9, .98), (.98, 1.01)):
            m = np.flatnonzero(s & (p >= lo) & (p < hi))
            if len(m) < 8: continue
            y = lambda b: np.average((x[b] - ch[b]) / (1 - np.average(ch[b], weights=w[b])), weights=w[b]) / ref
            sd = np.hypot(np.std([y(rng.choice(m, len(m))) for _ in range(500)]), y(m) * dref / ref)
            # floor for bins with few or no matches: binomial spread expected from p and the chance rate
            e = np.average(p[m], weights=w[m]); h = e * ref + (1 - e * ref) * ch[m].mean()
            sd = max(sd, (h * (1 - h) * (w[m] ** 2).sum()) ** .5 / w[m].sum() / (1 - ch[m].mean()) / ref)
            chi += ((y(m) - e) / sd) ** 2
            out.append(f'{e:.2f}->{y(m):.2f}±{sd:.2f}({len(m)})')
        print(f'  {label}: reference {ref:.3f}±{dref:.3f} ({len(v)})  chi2 {chi:.1f}/{len(out)}  ', '  '.join(out))
