"""同星互证：GRID-03B 与 GRID-04 装在同一颗卫星上，一颗星的显著候选在另一颗上有没有同时的超出。

对每个候选（03B 或 04）：
  - 本星：搜索窗 [start, stop] 内的计数（与搜索报的 count 对账用；03B 搜索前删了标定脉冲与
    同戳 ≥3 路簇，这里不删，所以本星计数 ≥ 搜索 count 是预期的）；
  - 本星与伴星：以窗中心为零点、半宽 W ∈ {0.5, 2, 5} ms 窗内的计数，本底率取 ±1 s 内去掉
    ±20 ms 的部分（四路合计、Event::keep 同款准入），给出期望、超出与泊松 P(≥n)；
  - 伴星时刻按未决项 26 对齐：t(04) = t(03B) + 0.46 ms。

事例准入：EVT_TYPE==1、PI ∈ [1, n_ch)、E_MIN ≥ 30 keV（同 grid_gap_lightcurve.py）。

用法: python3 grid_samesat.py <候选 CSV：sat,start,stop,count,cls> <输出 CSV>
"""
import csv, datetime as dt, os, sys
import numpy as np
from astropy.io import fits
from math import exp, lgamma, log

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid_gap_lightcurve import pass_files, ETH

REF = dt.datetime(2018, 1, 1, tzinfo=dt.timezone.utc)
LAG_04_MINUS_03B = 0.46e-3
HALF = (0.5e-3, 2e-3, 5e-3)
BKG_HALF, BKG_EXCL = 1.0, 0.02


def met(iso):
    head, _, frac = iso.rstrip("Z").partition(".")
    return (dt.datetime.fromisoformat(head).replace(tzinfo=dt.timezone.utc) - REF).total_seconds() + (
        float("0." + frac) if frac else 0.0)


def events(sat, t0, half):
    """t0 ± half 内四路合计的事例时刻；找不到覆盖 t0 的过境文件返回 None。"""
    for path in pass_files(sat, (REF + dt.timedelta(seconds=t0)).strftime("%Y-%m-%d")):
        with fits.open(path, memmap=False) as h:
            g = h["GTI"].data
            if not (float(g["START"][0]) <= t0 <= float(g["STOP"][0])):
                continue
            emin = np.asarray(h["EBOUNDS"].data["E_MIN"], float)
            T = []
            for k in range(4):
                e = h[f"EVENTS{k}"].data
                t = np.asarray(e["TIME"], float); pi = np.asarray(e["PI"], int); ty = np.asarray(e["EVT_TYPE"], int)
                ok = (pi >= 1) & (pi < emin.size)
                en = np.zeros(t.size); en[ok] = emin[pi[ok] - 1]
                m = (ty == 1) & ok & (en >= ETH) & (np.abs(t - t0) <= half)
                T.append(t[m])
            return np.sort(np.concatenate(T)), os.path.basename(path)
    return None, ""


def sf(n, mu):
    """P(X >= n | mu)。"""
    if n <= 0:
        return 1.0
    if mu <= 0:
        return 0.0
    return min(1.0, _tail(n, mu))


def _tail(n, mu):
    tot, k = 0.0, n
    while True:
        p = exp(k * log(mu) - mu - lgamma(k + 1))
        tot += p
        if p < 1e-18 * max(tot, 1e-300) or k > n + 2000:
            return tot
        k += 1


def measure(t, c):
    out = {}
    d = t - c
    side = (np.abs(d) <= BKG_HALF) & (np.abs(d) > BKG_EXCL)
    rate = side.sum() / (2 * (BKG_HALF - BKG_EXCL))
    out["rate"] = rate
    for w in HALF:
        n = int((np.abs(d) <= w).sum()); mu = rate * 2 * w
        tag = "%g" % (w * 1e3)
        out[f"n{tag}"] = n; out[f"mu{tag}"] = mu; out[f"p{tag}"] = sf(n, mu)
    return out


def main():
    src, dst = sys.argv[1], sys.argv[2]
    rows = list(csv.DictReader(open(src)))
    cols = ["sat", "start", "cls", "count_search", "count_own_win", "file_own", "file_partner"]
    for who in ("own", "par"):
        cols += [f"{who}_rate"] + [f"{who}_{q}{'%g' % (w * 1e3)}" for w in HALF for q in ("n", "mu", "p")]
    with open(dst, "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(cols)
        for r in rows:
            t0, t1 = met(r["start"]), met(r["stop"])
            c = 0.5 * (t0 + t1)
            partner = "GRID-04" if r["sat"] == "GRID-03B" else "GRID-03B"
            shift = LAG_04_MINUS_03B if partner == "GRID-04" else -LAG_04_MINUS_03B
            to, fo = events(r["sat"], c, BKG_HALF + 0.01)
            tp, fp = events(partner, c + shift, BKG_HALF + 0.01)
            line = [r["sat"], r["start"], r["cls"], r["count"]]
            line += [int(((to >= t0) & (to <= t1)).sum()) if to is not None else "", fo, fp]
            for t, cc in ((to, c), (tp, c + shift)):
                if t is None:
                    line += [""] * (1 + 3 * len(HALF)); continue
                m = measure(t, cc)
                line += ["%.1f" % m["rate"]]
                for w in HALF:
                    tag = "%g" % (w * 1e3)
                    line += [m[f"n{tag}"], "%.3f" % m[f"mu{tag}"], "%.3g" % m[f"p{tag}"]]
            wr.writerow(line); f.flush()
            print(r["sat"], r["start"][:23], r["cls"], fo != "", fp != "", flush=True)


if __name__ == "__main__":
    main()
