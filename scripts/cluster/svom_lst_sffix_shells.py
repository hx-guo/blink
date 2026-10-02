"""SVOM LST 腿按 sf 差一修正后的 fa 重跑，并检验放宽阈值后多出来的壳层。

复用仓库 scripts/diag_svom_lst_template_crosscheck.py 的 load / fit / matched_bkg /
rayleigh / hist_of（同一份分类口径、同一个两成分泊松似然、同一个经度三分区配平）。
模板只用 GBM 单点口径（陆地/近岸/远洋）。

零分布按 OQ 第 32c 条纠正后的抽法：照抄被检验样本（该类）的每日事件数分布，
被检验样本某天有 k 个，就随机挑一个同类本底日（该日至少 k 个）从中取 k 个；
抽出的样本对该类剩下的本底（扣掉抽中事件，按抽样的经度分区配平）拟 f，真值 0。

本底定义沿用脚本：fa > 1（fa 列，即传入 csv 的 fa）。

用法: python svom_lst_sffix_shells.py <pool.csv> <tag> [n_draw]
"""
import pickle
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diag_svom_lst_template_crosscheck import (load, fit, matched_bkg, rayleigh, hist_of,
                                               GBM, PT_NAMES, SECTORS, NB)

pool, tag = sys.argv[1], sys.argv[2]
N_DRAW = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
rng = np.random.default_rng(20261002)

cache = pool + ".rows.pkl"
if os.path.exists(cache):
    rows = pickle.load(open(cache, "rb"))
else:
    rows = load(pool)
    pickle.dump(rows, open(cache, "wb"))

bkg = [r for r in rows if r["fa"] > 1]
bkg_by_cls = {s: [r for r in bkg if r["pt"] == s] for s in range(3)}


class NullPool:
    """一个类的本底：按日分组的 (lst, sec) 数组，以及各经度分区的 LST 直方。"""

    def __init__(self, recs):
        self.days = {}
        for r in recs:
            self.days.setdefault(r["day"], []).append((r["lst"], r["sec"]))
        self.days = {k: np.array(v) for k, v in self.days.items()}
        self.keys = list(self.days)
        self.sizes = np.array([len(self.days[k]) for k in self.keys])
        self.sec_h = np.zeros((len(SECTORS), NB))
        for r in recs:
            self.sec_h[r["sec"], min(int(r["lst"] / 24.0 * NB), NB - 1)] += 1
        self.all_h = self.sec_h.sum(0)

    def matched(self, a):
        """抽出的样本对**剩下的**本底（扣掉抽中的事件）按经度分区配平。"""
        secs = a[:, 1].astype(int)
        w = np.bincount(secs, minlength=len(SECTORS)).astype(float)
        drawn = np.zeros_like(self.sec_h)
        np.add.at(drawn, (secs, np.minimum((a[:, 0] / 24.0 * NB).astype(int), NB - 1)), 1)
        rest = self.sec_h - drawn
        out = np.zeros(NB)
        for c in range(len(SECTORS)):
            if w[c] > 0 and rest[c].sum() > 0:
                out += rest[c] / rest[c].sum() * w[c]
        return out if out.sum() > 0 else self.all_h

    def draw(self, shape):
        got = []
        for k in shape:
            ok = np.nonzero(self.sizes >= k)[0]
            d = self.days[self.keys[ok[rng.integers(len(ok))]]]
            got.append(d[rng.choice(len(d), k, replace=False)])
        return np.concatenate(got)


null_pools = {s: NullPool(bkg_by_cls[s]) for s in range(3)}


def null_sigma(sub, s, n=N_DRAW):
    occ = {}
    for r in sub:
        occ[r["day"]] = occ.get(r["day"], 0) + 1
    shape = list(occ.values())
    P = null_pools[s]
    v = []
    for _ in range(n):
        a = P.draw(shape)
        h, _ = np.histogram(a[:, 0], bins=NB, range=(0, 24))
        v.append(fit(h.astype(float), GBM[PT_NAMES[s]], P.matched(a)))
    v = np.asarray(v)
    return float(v.mean()), float(v.std())


def cell(sub, s, with_null=True):
    k = [r for r in sub if r["pt"] == s]
    if len(k) < 15:
        return None
    f, lo, hi, d0 = fit(hist_of(k), GBM[PT_NAMES[s]], matched_bkg(bkg_by_cls[s], k), band=True)
    R, ph, p = rayleigh([r["lst"] for r in k])
    mu, sd = null_sigma(k, s) if with_null else (float("nan"), float("nan"))
    return dict(N=len(k), f=f, lo=lo, hi=hi, d0=d0, R=R, ph=ph, p=p, mu=mu, sd=sd)


def show(label, sub, classes=(0, 1, 2), with_null=True):
    print("\n== %s  N=%d ==" % (label, len(sub)))
    for s in classes:
        c = cell(sub, s, with_null)
        if c is None:
            print("  %-4s N<15" % PT_NAMES[s])
            continue
        print("  %-4s N=%4d  f=%+.2f [%+.2f,%+.2f] ΔlnL=%.1f | 零分布 均%+.3f σ=%.3f → (f-均)/σ=%+.1f"
              " | 自身峰 %.1f h R=%.3f p=%.1e"
              % (PT_NAMES[s], c["N"], c["f"], c["lo"], c["hi"], c["d0"], c["mu"], c["sd"],
                 (c["f"] - c["mu"]) / max(c["sd"], 1e-9), c["ph"], c["R"], c["p"]))


print("pool=%s tag=%s 去 is_train 后 %d 行；本底 fa>1 共 %d：陆地 %d 近岸 %d 远洋 %d；零分布 %d 次"
      % (pool, tag, len(rows), len(bkg), *[len(bkg_by_cls[s]) for s in range(3)], N_DRAW))

SEL = [
    ("显著 fa ≤ 1e-5", lambda r: r["fa"] <= 1e-5),
    ("显著、覆盖外", lambda r: r["fa"] <= 1e-5 and r["in_cov"] == "0"),
]
SHELLS = [
    ("(1e-5,1e-3]", 1e-5, 1e-3),
    ("(1e-3,1e-2]", 1e-3, 1e-2),
    ("(1e-2,1e-1]", 1e-2, 1e-1),
    ("(1e-5,1e-2] 合并", 1e-5, 1e-2),
    ("(0.1,1] 对照", 0.1, 1.0),
]
for label, sel in SEL:
    show(label, [r for r in rows if sel(r)])

if tag == "orig":
    # 对账用：OQ 32c 的纯本底档
    show("fa 0.1 .. 1（纯本底，对账 32c 远洋 σ=0.131）", [r for r in rows if 0.1 < r["fa"] <= 1.0])
    sys.exit(0)

for label, a, b in SHELLS:
    for cov_tag, cov in (("全部", None), ("覆盖外", "0"), ("覆盖内", "1")):
        sub = [r for r in rows if a < r["fa"] <= b and (cov is None or r["in_cov"] == cov)]
        show("壳 %s %s" % (label, cov_tag), sub)

# fa > 1 对照：本底本身是 fa>1，不能自己拟自己；改用 1<fa≤5 对 fa>5 的本底
print("\n== fa>1 对照：1<fa≤5 对 fa>5 本底（为此单列，本底定义仅此处改） ==")
bkg5 = {s: [r for r in rows if r["fa"] > 5 and r["pt"] == s] for s in range(3)}
for cov_tag, cov in (("全部", None), ("覆盖外", "0")):
    sub = [r for r in rows if 1 < r["fa"] <= 5 and (cov is None or r["in_cov"] == cov)]
    for s in range(3):
        k = [r for r in sub if r["pt"] == s]
        f, lo, hi, d0 = fit(hist_of(k), GBM[PT_NAMES[s]], matched_bkg(bkg5[s], k), band=True)
        R, ph, p = rayleigh([r["lst"] for r in k])
        print("  %s %-4s N=%5d f=%+.3f [%+.3f,%+.3f] ΔlnL=%.1f | 峰 %.1f h R=%.3f p=%.1e"
              % (cov_tag, PT_NAMES[s], len(k), f, lo, hi, d0, ph, R, p))

# 下垫面构成：各壳层远洋/陆地/近岸占比，对照本底端点 fa 5–20
print("\n== 下垫面构成（单点口径）==")


def comp(sel):
    c = np.array([sum(1 for r in rows if sel(r) and r["pt"] == s) for s in range(3)], float)
    return c


def line(lbl, c):
    n = c.sum()
    print("  %-30s N=%5d  " % (lbl, n) + "  ".join(
        "%s %4.1f±%.1f%%" % (PT_NAMES[s], 100 * c[s] / n, 100 * np.sqrt(max(c[s], 1)) / n)
        for s in range(3)))


cb = comp(lambda r: 5 < r["fa"] <= 20)
for label, sel in [("显著 ≤1e-5", lambda r: r["fa"] <= 1e-5),
                   ("显著 ≤1e-5 覆盖外", lambda r: r["fa"] <= 1e-5 and r["in_cov"] == "0")]:
    line(label, comp(sel))
for label, a, b in SHELLS + [("(1,5]", 1, 5)]:
    line(label, comp(lambda r, a=a, b=b: a < r["fa"] <= b))
    line(label + " 覆盖外", comp(lambda r, a=a, b=b: a < r["fa"] <= b and r["in_cov"] == "0"))
line("本底端点 (5,20]", cb)
pb = cb[2] / cb.sum()
print("  远洋占比下界 f ≥ 1 − p远洋/p本底（本底端点 p远洋 = %.3f）：" % pb)
for label, sel in [("显著 ≤1e-5", lambda r: r["fa"] <= 1e-5)] + [
        (l, (lambda r, a=a, b=b: a < r["fa"] <= b)) for l, a, b in SHELLS]:
    c = comp(sel)
    p = c[2] / c.sum()
    r_ = p / pb
    er = r_ * np.hypot(1 / np.sqrt(max(c[2], 1)), 1 / np.sqrt(max(cb[2], 1)))
    print("    %-22s p远洋=%.3f  f ≥ %.3f ± %.3f" % (label, p, 1 - r_, er))
