"""场线足点的快速版：AACGM-v2 共轭点代替逐步 IGRF 追线，输出列与 grid_footpoints.py 相同。

足点 = 候选处的 AACGM 修正磁纬/磁经，在 100 km 高度上分别取 +λ 与 −λ 反算回地理坐标。
路径长度用偶极场线弧长（L = 1/cos²λ，r = L·R_E·cos²λ'），从卫星所在磁纬积分到各足点磁纬；
飞行时间按 0.95c。AACGM 本身就是 IGRF 追线到偶极等效顶点定义的，足点位置与逐步追线同源；
弧长是偶极近似，与 grid_footpoints.py 的对照见 OPEN-QUESTIONS 未决项 27。

用法:
    python3 scripts/grid/grid_footpoints_aacgm.py <features.csv> <tgfs_*.json ...> -o <CSV>
"""
import argparse, csv, json
from datetime import datetime

import numpy as np
import aacgmv2

R_E = 6371.2
FOOT_KM = 100.0
C_KM_S = 299792.458


def arc(L, lam1, lam2, n=400):
    """偶极场线 r = L R_E cos²λ 上 λ1→λ2 的弧长 (km)。"""
    lam = np.linspace(lam1, lam2, n)
    ds = L * R_E * np.cos(lam) * np.sqrt(1.0 + 3.0 * np.sin(lam) ** 2)
    return abs(np.trapz(ds, lam))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features"); ap.add_argument("tgfs", nargs="+"); ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    sig = {}
    for p in a.tgfs:
        for r in json.load(open(p)):
            s = r["signal"]; sig[(s["instrument"], s["start"][:23])] = s
    rows = list(csv.DictReader(open(a.features)))
    out = []
    for r in rows:
        s = sig[(r["sat"], r["start"][:23])]
        if not s.get("position"):
            continue
        lat, lon = s["position"]["latitude"], s["position"]["longitude"]
        h = s["position"]["altitude"] / 1e3
        t = datetime.strptime(s["start"][:19], "%Y-%m-%dT%H:%M:%S")
        mlat, mlon, _ = aacgmv2.convert_latlon(lat, lon, h, t, method_code="G2A|TRACE")
        rec = dict(sat=r["sat"], start=s["start"], fa=r["fa"], dur_us=r["dur_us"], lon="%.3f" % lon,
                   lat="%.3f" % lat, alt_km="%.1f" % h, cls="")
        if not np.isfinite(mlat):
            # 磁赤道附近 AACGM 无定义：场线短、两足点都在星下点附近
            for hemi in "NS":
                rec.update({f"foot{hemi}_lon": "%.3f" % lon, f"foot{hemi}_lat": "%.3f" % lat,
                            f"path{hemi}_km": "%.0f" % h, f"reached{hemi}": 1})
        else:
            L = 1.0 / np.cos(np.radians(mlat)) ** 2
            lam_sat = np.arccos(np.sqrt(np.clip((R_E + h) / (L * R_E), 0, 1))) * np.sign(mlat)
            for hemi, sgn in (("N", 1.0), ("S", -1.0)):
                glat, glon, _ = aacgmv2.convert_latlon(sgn * abs(mlat), mlon, FOOT_KM, t, method_code="A2G|TRACE")
                lam_f = sgn * np.arccos(np.sqrt(np.clip((R_E + FOOT_KM) / (L * R_E), 0, 1)))
                rec.update({f"foot{hemi}_lon": "%.3f" % glon, f"foot{hemi}_lat": "%.3f" % glat,
                            f"path{hemi}_km": "%.0f" % arc(L, lam_sat, lam_f), f"reached{hemi}": int(np.isfinite(glat))})
        for hemi in "NS":
            rec[f"travel{hemi}_ms"] = "%.1f" % (float(rec[f"path{hemi}_km"]) / (0.95 * C_KM_S) * 1e3)
        out.append(rec)
    cols = ["sat", "start", "fa", "dur_us", "lon", "lat", "alt_km", "cls", "footN_lon", "footN_lat", "pathN_km",
            "reachedN", "footS_lon", "footS_lat", "pathS_km", "reachedS", "travelN_ms", "travelS_ms"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(out)
    print("footpoints", len(out), "of", len(rows))


if __name__ == "__main__":
    main()
