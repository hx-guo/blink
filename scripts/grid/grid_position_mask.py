"""天格显著候选的辐射带划分：用位置掩膜取代"候选窗本底 > 5000/秒"（OPEN-QUESTIONS 未决项 25/27）。

掩膜只用外部现成定义，不从本仓库候选里调参：
  - 南大西洋异常区：Fermi GBM 现行 SAA 多边形（GDT `GbmSaaPolygon5`，2010-07 起在用，
    Fermi 高度约 535 km，与天格 500-530 km 相近）；
  - 外辐射带：L >= 3（槽区外缘的常用界）。L 取 AACGM-v2（IGRF 追线到偶极等效顶点）
    在候选高度处的修正磁纬 λ，L = 1/cos²λ。

输出每个候选的 L、是否在多边形内、旧分类（5000/秒）与新分类，打印两种划分的列联表。

用法:
    python3 scripts/grid/grid_position_mask.py <set_dir> -o <CSV>
    （set_dir 里要有 features_sig.csv、t90.csv、tgfs_grid0*.json，即 set_v19 的布局）
"""
import argparse, csv, glob, json, os, sys
from datetime import datetime

import numpy as np
import aacgmv2
from matplotlib.path import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "talks"))
from plot_grid_talk import load  # noqa: E402

# GDT gdt-fermi src/gdt/missions/fermi/gbm/saa.py, GbmSaaPolygon5
SAA_LAT = [-30.000, -19.867, -9.733, 0.400, 2.000, 2.000, -1.000, -6.155, -8.880, -14.220, -18.404, -30.000]
SAA_LON = [33.900, 12.398, -9.103, -30.605, -38.400, -45.000, -65.000, -84.000, -89.200, -94.300, -94.300, -86.100]
SAA_PATH = Path(np.column_stack([SAA_LON, SAA_LAT]), closed=False)
L_OUTER = 3.0
HIGH_RATE = 5000.0   # 旧口径，只为列联表
# 方案 M2 的本底项：各星自己的安静本底（|偶极磁纬| < 33°、posatt 段、四路合计的中位，
# OPEN-QUESTIONS 未决项 17 (4) 表，由全部曝光而非候选算出）的 K 倍。
QUIET_MEDIAN = {"GRID-03B": 393.3, "GRID-04": 686.8, "GRID-07": 533.5, "GRID-02": 705.2}
QUIET_K = 10.0


def in_saa(lon, lat):
    lon = (np.asarray(lon) + 180.0) % 360.0 - 180.0
    return SAA_PATH.contains_points(np.column_stack([lon, lat]))


def l_shell(lat, lon, alt_km, when):
    out = np.full(len(lat), np.nan)
    for i, (la, lo, h, t) in enumerate(zip(lat, lon, alt_km, when)):
        if not np.isfinite(la):
            continue
        mlat, _, _ = aacgmv2.convert_latlon(la, lo, h, t, method_code="G2A|TRACE")
        if np.isfinite(mlat):
            out[i] = 1.0 / np.cos(np.radians(mlat)) ** 2
        else:          # AACGM 在磁赤道附近无定义（顶点低于参考高度）：L ≈ 1
            out[i] = 1.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set_dir")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    tg = sorted(glob.glob(os.path.join(a.set_dir, "tgfs_grid0*.json")))
    d = load(os.path.join(a.set_dir, "features_sig.csv"), os.path.join(a.set_dir, "t90.csv"), tg)
    alt = {}
    for p in tg:
        for r in json.load(open(p)):
            s = r["signal"]
            k = (s["instrument"], s["start"][:23])
            alt[k] = s["position"]["altitude"] / 1e3 if s.get("position") else np.nan
    keys = list(zip(d["sat"], d["start"]))
    h = np.array([alt.get(k, np.nan) for k in keys])
    # 旧口径与 plot_grid_slides.py 一字不差：特征表的 mean / dur_us
    rs = np.array([float(r["mean"]) / (float(r["dur_us"]) * 1e-6)
                   for r in csv.DictReader(open(os.path.join(a.set_dir, "features_sig.csv")))])
    when = [datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S") for s in d["start"]]
    L = l_shell(d["lat"], d["lon"], np.where(np.isfinite(h), h, 520.0), when)
    saa = in_saa(d["lon"], d["lat"])
    belt = saa | (L >= L_OUTER)
    q = np.array([QUIET_MEDIAN[x] for x in d["sat"]])
    belt2 = belt | (rs > QUIET_K * q)

    def cls(hi):
        return np.where(hi, "belt", np.where(d["corner_a"], "A", np.where(d["corner_b"], "B", "mid")))
    old = cls(rs > HIGH_RATE)
    new = cls(belt)
    new2 = cls(belt2)
    names = ["belt", "A", "B", "mid"]
    for tag, c in (("M1 = SAA | L>=3", new), ("M2 = M1 | rate > %g x quiet" % QUIET_K, new2)):
        print("==", tag)
        print("rows", len(keys), " old:", {n: int((old == n).sum()) for n in names},
              " new:", {n: int((c == n).sum()) for n in names})
        print("old \\ new " + " ".join("%6s" % n for n in names))
        for o in names:
            print("%-9s " % o + " ".join("%6d" % ((old == o) & (c == n)).sum() for n in names))
        for n in names:
            m = c == n
            print("new %-4s assoc %d  sats %s" % (n, int(d["assoc"][m].sum()),
                  {s: int((d["sat"][m] == s).sum()) for s in np.unique(d["sat"][m])}))
    # M2 的本底项对 K 的灵敏度
    for k in (3, 5, 10, 15, 20):
        c = cls(belt | (rs > k * q))
        print("K=%-3g" % k, {n: int((c == n).sum()) for n in names})
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sat", "start", "lon", "lat", "alt_km", "mlat_dipole", "L_aacgm", "in_saa",
                    "rate_search", "t90_us", "assoc", "class_old", "class_m1", "class_m2"])
        for i, k in enumerate(keys):
            w.writerow([k[0], k[1], "%.2f" % d["lon"][i], "%.2f" % d["lat"][i], "%.1f" % h[i],
                        "%.2f" % d["mlat"][i], "%.3f" % L[i], int(saa[i]), "%.0f" % rs[i],
                        "%.0f" % d["t90"][i], int(d["assoc"][i]), old[i], new[i], new2[i]])


if __name__ == "__main__":
    main()
