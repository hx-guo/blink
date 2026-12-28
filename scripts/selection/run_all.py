"""Numbers of docs/status-2612/selection.md.    python run_all.py POOL_DIR OUT_DIR

Fits every pool, tests the result with lightning, lists the selection options, writes calibration.json
and the arrays of the figures.
"""
import json, os, sys
import numpy as np
from purity import Calibration, lightning_fraction

U = 1e-6
LAT = [13, 26]
# live: years of live time; sig, bg: fa ranges of the lightning templates of TGFs and of background
CFG = {
    'hxmt': dict(pool='hxmt_v9', fa_max=20., dur=[60 * U, 150 * U, 400 * U], lat=LAT, live=6.27, sig=(1e-12, 1e-6), bg=(5, 20)),
    'gbm': dict(pool='gbm2016_pv', fa_max=20., dur=[150 * U, 400 * U], lat=LAT[:1], live=3.09, sig=(0, 1e-8), bg=(5, 20)),
    'gbm_nopair': dict(pool='gbm2016', fa_max=20., dur=[150 * U, 400 * U], lat=LAT[:1], live=3.09, sig=(0, 1e-8), bg=(5, 20)),
    'gbm_full': dict(pool='gbm_full', fa_max=20., dur=[150 * U, 400 * U], lat=LAT[:1], live=np.nan, sig=(0, 1e-8), bg=(5, 20)),
    'svom': dict(pool='svom_v10', fa_max=700., dur=[150 * U, 400 * U], lat=LAT, live=1.9395, sig=(0, 1e-6), bg=(100, 700)),
    'svom_v9a': dict(pool='svom_v9a', fa_max=700., dur=[150 * U, 400 * U], lat=LAT, live=1.697, sig=(0, 1e-6), bg=(100, 700)),
    # Not a valid calibration (see selection.md): the result moves with fa_max; these settings were chosen by
    # their agreement with lightning. fa = fa_m; lightning only for fa_m <= 1e-3, background template from the candidates the chain rejects
    'gecam_b': dict(pool='gecam_b', fa_max=10., dur=[400 * U], lat=[], live=1.481, sig=(0, 1e-8), bg=None),
    'gecam_c': dict(pool='gecam_c', fa_max=.1, dur=[], lat=LAT[:1], live=1.215, sig=(0, 1e-12), bg=None),
}
PBINS = [0, .02, .1, .3, .5, .7, .9, .97, .99, .998, 1.001]


def load(pools, name):
    c = CFG[name]
    d = dict(np.load(f'{pools}/{c["pool"]}.npz'))
    m = ~d['veto'] & (d['fa'] <= c['fa_max'])
    v = d['veto'] & d['cover'] & ~d['assoc']
    band = np.searchsorted(LAT, np.abs(d['lat']), 'right')
    zv = np.array([(d['coinc'][v & (band == l)] == 0).mean() if (v & (band == l)).any() else 0 for l in range(3)])
    d = {k: x[m] for k, x in d.items() if x.ndim}
    d['zv'] = zv
    d['cls'] = np.where(d['assoc'], 0, np.where(d['coinc'] == 0, 1, 2))
    d['X'] = (d['fa'], d['dur'], d['lat'])
    return c, d


def calibrate(c, d, sel=slice(None), **over):
    q = dict(c, **over)
    return Calibration(*(x[sel] for x in d['X']), q['fa_max'], q['dur'], q['lat'])


class Lightning:
    """Class templates; the background one per latitude band (strokes are rarer near high-latitude tracks)."""

    def __init__(self, c, d):
        s = d['cover'] & (d['fa'] > c['sig'][0]) & (d['fa'] <= c['sig'][1])
        self.ns, co = s.sum(), d['coinc'][s].mean()
        n = np.array([(d['cls'][s] == j).sum() for j in range(3)])
        self.s = n / self.ns + np.array([-co, 0, co])
        self.d, self.band = d, np.searchsorted(LAT, np.abs(d['lat']), 'right')
        self.zb = np.zeros(3) if c['bg'] else d['zv']
        for l in range(3) if c['bg'] else ():
            b = d['cover'] & (d['fa'] > c['bg'][0]) & (d['fa'] <= c['bg'][1]) & (self.band == l)
            if b.any():
                f = (d['assoc'][b].mean() - d['coinc'][b].mean()) / self.s[0]     # TGFs left in the background range
                self.zb[l] = ((d['cls'][b] == 1).mean() - f * self.s[1]) / (1 - f)

    def background(self, m, weight=None):
        """Background template of the candidates m (weight: their background probability)."""
        w = np.ones(m.sum()) if weight is None else weight[m] + 1e-9
        a = np.average(self.d['coinc'][m], weights=w) + 1e-5
        z = np.average(self.zb[self.band[m]], weights=w)
        return np.array([a, z, 1 - a - z])

    def counts(self, m):
        return np.array([(self.d['cls'][m] == j).sum() for j in range(3)])

    def fraction(self, m, p):
        return lightning_fraction(self.counts(m), self.s, self.background(m, 1 - p), p[m].mean())

    def contamination(self, m, p):
        """Background in m from the candidates without any stroke nearby: estimate, error, upper bound
        (all of them background)."""
        N, z, zb = m.sum(), (self.d['cls'][m] == 1).sum(), self.background(m, 1 - p)[1]
        zs = self.s[1]
        return ((z - zs * N) / (zb - zs), np.hypot(np.sqrt(z + .25), N * np.sqrt(max(zs, 1 / self.ns) / self.ns)) / (zb - zs), z / zb)


def cross_fit(c, d, **over):
    """p of every candidate from the fit to the other half of the days."""
    odd = np.floor(d['t'] / 86400).astype(int) % 2 == 1
    p = np.empty(len(odd))
    for h in (odd, ~odd):
        p[~h] = calibrate(c, d, h, **over).p(*(x[~h] for x in d['X']))
    return p


def gate_for(p, X):
    """Lowest p_tgf that keeps the mean of 1 - p of the selection at or below X."""
    o = np.sort(p)[::-1]
    k = np.flatnonzero(np.cumsum(1 - o) / np.arange(1, len(o) + 1) <= X)[-1]
    return o[k]


def main(pools, out, *only):
    os.makedirs(out, exist_ok=True)
    rng, cal = np.random.default_rng(2612), {}
    for name in only or [k for k in CFG if k != 'gbm_full']:     # gbm_full: gbm_check.py
        c, d = load(pools, name)
        C = cal[name] = calibrate(c, d)
        L, fa, cov = Lightning(c, d), d['fa'], d['cover']
        print(f'\n======== {name}: {c["pool"]}, {len(fa)} candidates with fa <= {c["fa_max"]:g}, {c["live"]} yr live')
        ed = np.r_[np.arange(0, 26, 1.5), 60, 100, 170, 710]
        lab = lambda e, k, f: f'{([0] + list(e))[k] * f:.0f}-' + (f'{e[k] * f:.0f}' if k < len(e) else '')
        for k, (q, e) in enumerate(zip(C.par, C.errors())):
            g = C.gof(*d['X'], k, ed)
            print(f'  dur {lab(c["dur"], k // C.nl, 1e6):8s} us |lat| {lab(c["lat"], k % C.nl, 1):6s} N {C.n[k]:6d}  B {q[0]:7.0f}±{e[0]:4.0f}  beta1 {q[1]:.3f}±{e[1]:.3f}  '
                  f'A {q[2]:5.0f}±{e[2]:3.0f}  beta2 {q[3]:.4f}±{e[3]:.4f}  GOF {g[0]:5.1f}/{g[1]} p={g[2]:.3f} | fa at p=.5/.8/.9/.95: '
                  + ' '.join(f'{C.fa_gate(x)[k]:.1e}' for x in (.5, .8, .9, .95)))
        p, pcv = C.p(*d['X']), cross_fit(c, d)
        print(f'  background with fa<=1e-5: extrapolated {C.background_below(1e-5):.2f}')
        print(f'  lightning templates (associated, no stroke, other): TGF {L.s.round(4)} (N={L.ns}); background no-stroke fraction by latitude band {L.zb.round(3)}')

        print('  background per fa bin inside the WWLLN coverage: model | no-stroke count | association')
        rows, es = [], [0, 1e-12, 1e-8, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 5, 20] + ([100, 700] if c['fa_max'] > 20 else [])
        for lo, hi in zip(es, es[1:]):
            m = cov & (fa > lo) & (fa <= hi)
            N, a = m.sum(), d['assoc'][m].sum()
            if N == 0:
                continue
            z = L.contamination(m, p)
            b, eb = N - (a - d['coinc'][m].sum()) / L.s[0], np.sqrt(a + 1 + a * a * (1 - L.s[0]) / (L.s[0] * L.ns)) / L.s[0]
            rows.append((lo, hi, N, (1 - p[m]).sum(), z[0], z[1], b, eb))
            print(f'    {lo:6.0e}-{hi:6.0e} N {N:6d} | {(1 - p[m]).sum():9.2f} | {z[0]:9.1f} ± {z[1]:6.1f} | {b:9.1f} ± {eb:6.1f}')
        np.save(f'{out}/bg_{name}.npy', np.array(rows))

        print('  reliability: p from the other half of the days against lightning')
        rel = []
        for lo, hi in zip(PBINS, PBINS[1:]):
            m = cov & (pcv >= lo) & (pcv < hi)
            if m.sum() >= 5:
                r = L.fraction(m, pcv)
                rel.append((lo, hi, m.sum(), pcv[m].mean(), *r))
                print(f'    p {lo:5.3f}-{hi:5.3f} N {m.sum():6d}  predicted {pcv[m].mean():.3f}  lightning {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]  2dlnL {r[3]:.1f}')
        rel = np.array(rel)
        np.save(f'{out}/rel_{name}.npy', rel)
        k = (rel[:, 0] >= .02) & (rel[:, 0] < .99)
        print(f'    0.02<=p<0.99: chi2 {rel[k, 7].sum():.1f}/{k.sum()}; TGFs lightning / predicted {(rel[k, 4] * rel[k, 2]).sum() / (rel[k, 3] * rel[k, 2]).sum():.3f}'
              f' ± {np.sqrt((((rel[k, 6] - rel[k, 5]) / 2 * rel[k, 2]) ** 2).sum()) / (rel[k, 3] * rel[k, 2]).sum():.3f}')

        cur = fa <= 1e-5
        draws = [C.draw(rng).p(*d['X']) for _ in range(60)]
        alt = [calibrate(c, d, h).p(*d['X']) for h in (d['t'] < np.median(d['t']), d['t'] >= np.median(d['t']))]
        fm = c['fa_max'] / 10
        low = np.where(fa <= fm, calibrate(c, d, fa <= fm, fa_max=fm).p(*d['X']), 0)
        print('  options (N; stat = parameter errors; sys = the two halves of the mission, fit range fa_max/10)')

        def show(lab, m, gate=None, X=None):
            f = lambda x: (x >= (gate if X is None else gate_for(x, X))).sum()
            var = f' stat ±{np.std([f(x) for x in draws]):.0f} sys {[int(f(x) - m.sum()) for x in alt + [low]]}' if gate else ''
            z = L.contamination(m & cov, p)
            r = m.sum() / max((m & cov).sum(), 1)
            print(f'    {lab:10s} N {m.sum():5d}{var}  bg {(1 - p[m]).sum():6.1f} ({(1 - p[m]).mean():.4f})  lightning bg {z[0] * r:6.1f}±{z[1] * r:4.1f} ({z[0] * r / m.sum():+.4f}), at most {z[2] * r:.0f} ({z[2] * r / m.sum():.4f})'
                  f'  assoc {(m & d["assoc"]).sum()}  vs fa<=1e-5: +{(m & ~cur).sum()} -{(cur & ~m).sum()}' + (f'  gate {gate:.3f} far {C.background(gate) / c["live"]:.2f}/yr' if gate else ''))

        show('fa<=1e-5', cur)
        for P0 in (.5, .8, .9, .95):
            show(f'p>={P0}', p >= P0, P0)
        for X in (.01, .03, .05):
            show(f'cont<={X}', p >= gate_for(p, X), gate_for(p, X), X)

        # offline: the lightning class as a likelihood ratio on top of p_tgf
        lr = np.ones(len(p))
        zb = L.zb[L.band]
        lr[cov] = np.select([d['cls'] == 0, d['cls'] == 1], [L.s[0] / np.maximum(d['coinc'], 1e-5), max(L.s[1], 1 / L.ns) / zb],
                            L.s[2] / (1 - zb))[cov]
        po = p * lr / (p * lr + 1 - p)
        old = cur | (d['assoc'] & (fa <= 1))
        print(f'  offline, posterior with lightning; current rule fa<=1e-5 or (fa<=1 and associated): N {old.sum()}, sum(1-p) {(1 - po[old]).sum():.1f}')
        for P0 in (.5, .8, .9, .95):
            m = po >= P0
            print(f'    p_offline>={P0}: N {m.sum()}  associated {(m & d["assoc"]).sum()}  bg {(1 - po[m]).sum():.1f} ({(1 - po[m]).mean():.4f})  vs current +{(m & ~old).sum()} -{(old & ~m).sum()} (associated -{(old & ~m & d["assoc"]).sum()})')
        np.savez(f'{out}/cand_{name}.npz', t=d['t'], fa=fa, p=p, p_offline=po, dur=d['dur'], lat=d['lat'])

    json.dump({n: dict(pool=CFG[n]['pool'], fa_max=CFG[n]['fa_max'], duration_edges_us=[round(x * 1e6) for x in CFG[n]['dur']],
                       latitude_edges_deg=CFG[n]['lat'], live_years=CFG[n]['live'],
                       groups=[dict(duration_bin=k // C.nl, latitude_bin=k % C.nl, background=round(q[0], 1), background_index=round(q[1], 4),
                                    signal=round(q[2], 1), signal_index=round(q[3], 5)) for k, q in enumerate(C.par)])
               for n, C in cal.items()}, open(f'{out}/calibration.json', 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:])
