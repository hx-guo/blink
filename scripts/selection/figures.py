"""Figures of docs/status-2612/selection.md.    python figures.py RUN_ALL_OUT_DIR FIG_DIR"""
import os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from cjk_font import FAMILIES

plt.rcParams.update({'font.family': FAMILIES, 'font.size': 9, 'axes.unicode_minus': False, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e3', 'grid.linewidth': .6, 'axes.axisbelow': True})
out, figs = sys.argv[1:3]
os.makedirs(figs, exist_ok=True)
BLUE, ORANGE, INK = '#257de0', '#f47230', '#52514e'
NAMES = [('hxmt', 'HXMT/HE'), ('gbm', 'Fermi/GBM，否决溢出对'), ('gbm_nopair', 'Fermi/GBM，不否决'), ('svom', 'SVOM/GRM')]

f, ax = plt.subplots(1, 4, figsize=(12, 3.3), sharey=True, constrained_layout=True)
for a, (k, t) in zip(ax, NAMES):
    r = np.load(f'{out}/rel_{k}.npy')
    a.plot([0, 1], [0, 1], color=INK, lw=1, ls='--')
    a.errorbar(r[:, 3], r[:, 4], [np.maximum(r[:, 4] - r[:, 5], 0), np.maximum(r[:, 6] - r[:, 4], 0)], fmt='o', color=BLUE, ms=5, lw=1.5)
    a.set(title=t, xlabel=r'预测的 $p_\mathrm{tgf}$（另一半日期拟合）', xlim=(-.03, 1.03), ylim=(-.03, 1.05))
ax[0].set_ylabel('闪电数据给出的 TGF 比例')
f.savefig(f'{figs}/reliability.png', dpi=170)

f, ax = plt.subplots(1, 4, figsize=(12, 3.5), constrained_layout=True)
for a, (k, t) in zip(ax, NAMES):
    b = np.load(f'{out}/bg_{k}.npy')
    b = b[b[:, 0] >= 1e-8]
    x = np.sqrt(b[:, 0] * b[:, 1])
    a.plot(x, b[:, 2], '-', color=INK, lw=1, label='全部候选')
    a.plot(x, b[:, 3], '-', color=BLUE, lw=2, label='本底：模型')
    ok = b[:, 4] > 0
    lo = np.minimum(b[ok, 5], b[ok, 4] * .95)
    a.errorbar(x[ok], b[ok, 4], [lo, b[ok, 5]], fmt='o', color=ORANGE, ms=5, lw=1.5, label='本底：附近无闪电的候选推得')
    a.plot(x[~ok], b[~ok, 5], 'v', color=ORANGE, ms=5, mfc='none', label='同上，1σ 上限' if (~ok).any() else None)
    a.set(xscale='log', yscale='log', title=t, xlabel='名义 $f_a$（每年）', ylim=(.05, None))
    a.invert_xaxis()
ax[0].set_ylabel('每个 $f_a$ 档的候选数（WWLLN 覆盖内）')
h, l = ax[3].get_legend_handles_labels()
f.legend(h, l, loc='outside lower center', ncol=4, frameon=False)
f.savefig(f'{figs}/background.png', dpi=170)
