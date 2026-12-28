"""Further tests of the purity calibration.    python checks.py POOL_DIR SHUFFLE_DIR

1 which candidate properties the calibration must be split by; 2 anticoincidence (HXMT), independent of
lightning; 3 the 2017-24 calibration on 2025-26 (HXMT); 4 solar time (HXMT, SVOM); 5 shuffled streams;
6 chance level of the lightning association from time-shifted pools (GBM).
"""
import glob, sys
import numpy as np
from run_all import CFG, LAT, U, Lightning, calibrate, cross_fit, load
from purity import Calibration, lightning_fraction

pools, shuf = sys.argv[1:3]
NAMES = ('hxmt', 'gbm', 'svom')

print('=== 1. split of the calibration: 2 delta lnL of lightning against the cross-fitted p, summed over cells of |lat| x duration x p (0.02-0.995)')
for name in NAMES:
    c, d = load(pools, name)
    L = Lightning(c, d)
    du = np.searchsorted(c['dur'], d['dur'], 'right')
    for lab, o in (('none', dict(dur=[], lat=[])), ('latitude', dict(dur=[])), ('duration', dict(lat=[])), ('both', {})):
        p = cross_fit(c, d, **o)
        chi = n = 0
        for l in range(3):
            for u in range(len(c['dur']) + 1):
                for lo, hi in ((.02, .2), (.2, .5), (.5, .8), (.8, .95), (.95, .995)):
                    m = d['cover'] & (L.band == l) & (du == u) & (p >= lo) & (p < hi)
                    if m.sum() >= 8:
                        chi += L.fraction(m, p)[3]; n += 1
        print(f'  {name} split by {lab:9s} chi2 {chi:6.1f} / {n} cells;  N(p>=0.9) {(calibrate(c, d, **o).p(*d["X"]) >= .9).sum()}')

print('\n=== 2. HXMT anticoincidence: TGF share of candidates NOT associated with lightning')
c, d = load(pools, 'hxmt')
raw = dict(np.load(f'{pools}/hxmt_v9.npz'))
acd = np.load(f'{pools}/hxmt_acd.npy').astype(float)        # n, n_acd, n_acd_multi, n_bg, n_acd_bg, same order as the pool
acd = acd[~raw['veto'] & (raw['fa'] <= 20)]
p = calibrate(c, d).p(*d['X'])
x = acd[:, 1] / acd[:, 0]
ed = np.array([-.01, .05, .12, .2, .3, .45, 1.01])
band = np.searchsorted(LAT, np.abs(d['lat']), 'right')
print(f'  anticoincidence share of the events in the window, median: associated {np.median(x[d["assoc"] & (d["fa"] < .1)]):.3f}, background (fa>1, no stroke) {np.median(x[(d["cls"] == 1) & (d["fa"] > 1)]):.3f}')
print('  background candidates (no stroke nearby, |lat|>=26), median share by fa: ' + ', '.join(
    f'{lo:.0e}: {np.median(x[k]):.3f} (N={k.sum()})' for lo in (1e-3, 1e-2, 1e-1, 1.) for k in [(d['cls'] == 1) & (band == 2) & (d['fa'] > lo) & (d['fa'] <= lo * 10)]))
g = np.random.default_rng(1)
for lo, hi in ((1e-12, 1e-8), (1e-8, 1e-5), (1e-5, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 1), (1, 20)):
    m = (d['fa'] > lo) & (d['fa'] <= hi) & ~d['assoc']
    # TGFs: associated candidates of similar brightness; background: no stroke nearby at |lat|>=26 at the same fa
    # (fa > 1e-3; below it the 1e-3..1e-2 sample). The share drops with fa in the background too.
    s = d['assoc'] & (d['fa'] > max(lo / 100, 1e-14)) & (d['fa'] <= min(hi * 10, 1e-1))
    bl = max(lo, 1e-3)
    b = (d['cls'] == 1) & (band == 2) & (d['fa'] > bl) & (d['fa'] <= max(hi, 1e-2))
    hs, hb = (np.histogram(x[k], ed)[0] + .5 for k in (s, b))
    n = np.histogram(x[m], ed)[0]
    r = lightning_fraction(n, hs / hs.sum(), hb / hb.sum(), p[m].mean())
    bs = np.std([lightning_fraction(n, g.dirichlet(hs), g.dirichlet(hb))[0] for _ in range(200)])
    q = p[m] * (1 - .375) / (p[m] * (1 - .375) + 1 - p[m])
    print(f'  fa {lo:.0e}-{hi:.0e} N {m.sum():6d}  anticoincidence {r[0]:.3f} ± {np.hypot((r[2] - r[1]) / 2, bs):.3f}   p_tgf {q.mean():.3f}  (background template N {b.sum()})')

print('\n=== 3. HXMT 2025-26, parameters of 2017-24')
r = dict(np.load(f'{pools}/hxmt_rt.npz'))
X = (r['fa'], r['dur'], r['lat'])
C0, C1 = calibrate(c, d), Calibration(*X, 20., c['dur'], c['lat'])
for k in range(len(C0.par)):
    a, b, e = C0.par[k], C1.par[k], C1.errors()[k]
    print(f'  group {k:2d}: beta1 {a[1]:.3f} -> {b[1]:.3f}±{e[1]:.3f}  beta2 {a[3]:.4f} -> {b[3]:.4f}±{e[3]:.4f}  A/B {a[2]/a[0]:.4f} -> {b[2]/b[0]:.4f}±{b[2]/b[0]*np.hypot(e[2]/b[2], e[0]/b[0]):.4f}')
a, b = C0.p(*X), C1.p(*X)
for g in (.5, .8, .9, .95):
    k = a >= g
    print(f'  p>={g}: frozen N {k.sum()}, refitted N {(b >= g).sum()}, in common {(k & (b >= g)).sum()}; background of the frozen selection: {(1 - a[k]).sum():.1f} (frozen), {(1 - b[k]).sum():.1f} (refitted)')
print(f'  N(fa<=1e-5) {(r["fa"] <= 1e-5).sum()}; without GRB veto in this pool')

print('\n=== 4. local solar time (8 bins of 3 h), TGF share relative to the fa<=1e-8 unassociated sample')
for name in ('hxmt', 'svom'):
    c, d = load(pools, name)
    p = cross_fit(c, d)
    lst = (d['t'] / 3600 + d['lon'] / 15) % 24
    low = np.abs(d['lat']) < 26
    h = lambda m: np.histogram(lst[m & low], np.arange(0, 25, 3))[0]
    s = h((d['fa'] <= 1e-8) & ~d['assoc']) + .5
    b = h((d['fa'] > c['bg'][0]) & ~d['assoc']) + .5
    print(f'  {name}: template TGF {(s / s.sum()).round(3)} background {(b / b.sum()).round(3)}')
    for lo, hi in ((0, .02), (.02, .2), (.2, .5), (.5, .8), (.8, .95), (.95, .999)):
        m = (p >= lo) & (p < hi) & ~d['assoc']
        q = p[m & low] * .625 / (p[m & low] * .625 + 1 - p[m & low])
        q = np.where(d['cover'][m & low], q, p[m & low])
        f = lightning_fraction(h(m), s / s.sum(), b / b.sum(), q.mean())
        print(f'    p {lo}-{hi} N {(m & low).sum():6d}  p_tgf {q.mean():.3f}  solar time {f[0]:.3f} [{f[1]:.3f}, {f[2]:.3f}]  2dlnL {f[3]:.1f}')

print('\n=== 5. shuffled streams, groups moved within 0.1-1 s or events independently: no TGF survives; candidates below fa')
for sub, name, col, fcol in (('shuf2', 'hxmt', 2, 7), ('gshuf', 'gbm', 1, 6), ('sshuf', 'svom', 1, 6)):
    v, H = {}, set()
    for f in glob.glob(f'{shuf}/{sub}/*.csv'):
        for l in open(f):
            q = l.strip().split(',')
            if l[0] == '#':
                H.add(' '.join(l.split()[1:3] if sub == 'shuf2' else l.split()[1:2]))
            elif len(q) > fcol:
                try: v.setdefault(q[col], []).append(float(q[fcol]))
                except ValueError: pass
    for k in ('G:0.1', 'G:1', 'I:1'):
        a = np.array(v.get(k, [])); a = a[a <= 20]
        print(f'  {name} {k:6s} {len(H)} h: ' + '  '.join(f'fa<={x:g}: {(a <= x).sum()}' for x in (20, 1, .1, 1e-2, 1e-3, 1e-5)))

print('\n=== 6. GBM association with the pool shifted by 300 s: observed / expected from coincidence_probability')
for k in ('m300', 'p300'):
    q = np.load(f'{pools}/gbm_{k}.npz')
    print(f'  {k}: {q["assoc"].sum()} / {q["coinc"].sum():.1f}')
