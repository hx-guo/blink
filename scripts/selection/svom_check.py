"""SVOM v10: burst rule on the admitted candidates, month by month, March 2025.   python svom_check.py POOL_DIR DAYS_CSV"""
import csv, sys, collections
import numpy as np
from run_all import CFG, calibrate, load

pools, days = sys.argv[1:3]
c, d = load(pools, 'svom')
C = calibrate(c, d)
r = dict(np.load(f'{pools}/svom_v10.npz'))
r['p'] = np.where(r['fa'] <= c['fa_max'], C.p(r['fa'], r['dur'], r['lat']), 0)
iso = lambda t: str(np.datetime64(int(round(t * 1e3)), 'ms'))
nt = ~r['train']
burst = nt & r['veto']
noz = nt & ~r['veto'] & np.isinf(r['z'])
notvet = nt & np.isnan(r['z'])
A = r['p'] >= .9
print('position missing', np.isnan(r['lat']).sum(), ' trains', (~nt).sum(), ' burst rule', burst.sum(), ' of these Z>5 itself', (burst & (r['z'] > 5) & np.isfinite(r['z'])).sum())
for lab, m in (('p>=0.9', A), ('fa<=1e-5', r['fa'] <= 1e-5), ('fa<=1e-3', r['fa'] <= 1e-3), ('p>=0.9 and fa>1e-5', A & (r['fa'] > 1e-5)), ('p>=0.9 and fa>1e-3', A & (r['fa'] > 1e-3)),
               ('fa<=1e-3 and p<0.9', ~A & (r['fa'] <= 1e-3))):
    m = m & nt
    k = m & ~r['veto']
    print(f'{lab:20s} before {m.sum():5d}  burst rule -{(m & burst).sum():3d} (associated {(m & burst & r["assoc"]).sum()})  kept {k.sum():5d}  without Z {(m & noz).sum()}  not vetted {(m & notvet).sum()}'
          f'  background {(1 - r["p"][k]).sum():.2f}  covered {(k & r["cover"]).sum()} associated {(k & r["assoc"]).sum()}  max Z kept {np.nanmax(np.where(np.isfinite(r["z"]) & k, r["z"], np.nan)):.2f}')
for lab, m in (('removed', A & burst), ('kept without Z', A & noz), ('kept, 2.7 < Z <= 5', A & nt & ~r['veto'] & (r['z'] > 2.7) & (r['z'] <= 5))):
    print(lab)
    for i in np.flatnonzero(m):
        print(f'   {iso(r["t"][i])} fa {r["fa"][i]:.1e} p {r["p"][i]:.3f} dur {r["dur"][i]*1e6:.0f}us Z {r["z"][i]:.2f} assoc {int(r["assoc"][i])}  gate {"fa<=1e-5" if r["fa"][i] <= 1e-5 else "fa<=1e-3" if r["fa"][i] <= 1e-3 else "new"}')
print('gates p=0.9:', ' '.join(f'{x:.1e}' for x in C.fa_gate(.9)))

live = collections.defaultdict(float)
for q in csv.DictReader(open(days)):
    live[q['day'][:4] + '-' + q['day'][4:6]] += float(q['live_s']) / 86400
mon = np.array([iso(t)[:7] for t in d['t']])
p = calibrate(c, d).p(*d['X'])
print('month live  pool/d  bg(20<fa<=700)/d  p>=0.9/d  <400us/d  median rate')
tab = []
for q in sorted(live):
    m, L = mon == q, live[q]
    tab.append((m.sum() / L, (m & (d['fa'] > 20)).sum() / L, (m & (p >= .9)).sum() / L, (m & (d['dur'] < 400e-6)).sum() / L, np.median(d['rate'][m])))
    print(f'  {q} {L:5.1f}  ' + '  '.join(f'{x:7.2f}' for x in tab[-1]))
e = np.array(tab); print('  rms of months / mean', (e.std(0) / e.mean(0)).round(3))
m3 = mon == '2025-03'
K = calibrate(c, d, ~m3)
pk = K.p(*d['X'])
print(f'March 2025: N {m3.sum()}  live {live["2025-03"]:.1f} d')
for g in (.5, .8, .9, .95):
    a, b = p >= g, pk >= g
    fr = live['2025-03'] / (sum(live.values()) - live['2025-03'])
    print(f'  p>={g}: all {a.sum()}, parameters without March {b.sum()} (+{(b & ~a).sum()} -{(a & ~b).sum()}); in March {(a & m3).sum()}, expected from the other months {(b & ~m3).sum() * fr:.1f}')
print('  largest change of p', np.abs(p - pk).max().round(4))
for k in range(len(C.par)):
    a, b, s = C.par[k], K.par[k], C.errors()[k]
    print(f'  group {k}: beta1 {a[1]:.4f} -> {b[1]:.4f} (±{s[1]:.4f})  beta2 {a[3]:.4f} -> {b[3]:.4f}  A {a[2]:.1f} -> {b[2]:.1f} (±{s[2]:.1f})')
# background only: March alone against the other months, slope and number, three durations
g = np.searchsorted(c['dur'], d['dur'], 'right')
for i in range(3):
    f = lambda m: (m & (g == i) & (d['fa'] > 1)).sum()
    x = lambda m: np.log(700 / d['fa'][m & (g == i) & (d['fa'] > 1)])
    fr = live['2025-03'] / (sum(live.values()) - live['2025-03'])
    sl = lambda v: (len(v) / v.sum(), len(v) ** .5 / v.sum())
    print(f'  fa>1, duration bin {i}: March {f(m3)} expected {f(~m3) * fr:.0f}; mean slope {sl(x(m3))[0]:.3f}±{sl(x(m3))[1]:.3f} against {sl(x(~m3))[0]:.3f}')
# is March unusual? the same drop-one-month change for every month
ch = []
for q in sorted(live):
    if (mon == q).sum() > 500:
        w = calibrate(c, d, mon != q).p(*d['X']) >= .9
        ch.append((int((w & ~(p >= .9)).sum()), int(((p >= .9) & ~w).sum()), q))
print('  drop one month, (+,-) at p>=0.9:', ch)
print('background of the shortest windows by month: N(fa>1) / expected from live time, slope')
s = (g == 0) & (d['fa'] > 1); tot = s.sum() / sum(live.values())
for q in sorted(live):
    m = s & (mon == q); y = np.log(700 / d['fa'][m])
    print(f'  {q} {m.sum():4d}/{tot * live[q]:.0f} {len(y) / y.sum():.3f}±{len(y) ** .5 / y.sum():.3f}', end='')
print()
k = m3 & (g == 0) & (p >= .9)
print('March, shortest windows, p>=0.9:', k.sum(), ' p<0.98:', [(iso(d['t'][i]), f'{d["fa"][i]:.1e}', round(p[i], 3)) for i in np.flatnonzero(k & (p < .98))])
