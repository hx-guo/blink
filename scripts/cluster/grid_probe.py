"""引导搜索的取数：给定别的星的高置信 TGF 时刻，导出四颗天格星在 t_ref ± 10 ms 内的逐事例。

对每个时刻 × 每颗星：找覆盖该时刻的过境文件（fits7 取字典序最大版本、GTI 覆盖），从 fits8
posatt 线性插值位置（POS_TYPE == 0 或经纬度 NaN 记为无位置解），算与源星下点的大圆距离。
距离 ≤ MAX_KM 或无位置解时导出：
  - [t_ref − 10 ms, t_ref + 10 ms] 内按 Event::keep 准入（EVT_TYPE==1、PI ∈ [1, n_ch)、
    E_MIN ≥ 30 keV）的事例：偏移 µs、探头号、沉积能量 sqrt(E_MIN·E_MAX) keV；
  - 两侧各 1 s（[−1 s, −20 ms] ∪ [+20 ms, +1 s]）的本底率；
  - GRID-03B 的事例时刻先加 0.45 ms（未决项 26：03B 时间戳整体早约 0.45 ms）。

用法: python3 grid_probe.py <probe CSV: src,t_ref_utc,...,src_lon,src_lat,...> <输出 CSV>
"""
import csv, datetime as dt, glob, os, sys
import numpy as np
from astropy.io import fits

G = "/gecamfs/Exchange/GSDC/missions/GRID"
REF = dt.datetime(2018, 1, 1, tzinfo=dt.timezone.utc)
SATS = ("GRID-02", "GRID-03B", "GRID-04", "GRID-07")
SHIFT = {"GRID-03B": 0.45e-3}
ETH = 30.0
HALF, BKG, EXCL = 10e-3, 1.0, 20e-3
MAX_KM = 1500.0


def met(iso):
    head, _, frac = iso.rstrip("Z").partition(".")
    return (dt.datetime.fromisoformat(head).replace(tzinfo=dt.timezone.utc) - REF).total_seconds() + (
        float("0." + frac) if frac else 0.0)


def latest(sat, prod, day):
    d = f"{G}/{sat}/{prod}/{day}"
    if not os.path.isdir(d):
        return []
    v = sorted(os.listdir(d))[-1]
    return sorted(glob.glob(f"{d}/{v}/*.fits"))


_gti = {}


def pass_index(sat, day):
    if (sat, day) not in _gti:
        out = []
        for f in latest(sat, "fits7", day):
            try:
                with fits.open(f, memmap=True) as h:
                    g = h["GTI"].data
                    out.append((f, float(g["START"][0]), float(g["STOP"][0])))
            except Exception as e:
                print("skip", f, e, file=sys.stderr)
        _gti[(sat, day)] = out
    return _gti[(sat, day)]


_pos = {}


def position(sat, day, t):
    if (sat, day) not in _pos:
        T, LA, LO, AL, PT = [], [], [], [], []
        for f in latest(sat, "fits8", day):
            try:
                with fits.open(f, memmap=True) as h:
                    d = h[1].data
                    T.append(np.asarray(d["TIME"], float)); LA.append(np.asarray(d["Latitude"], float))
                    LO.append(np.asarray(d["Longitude"], float)); AL.append(np.asarray(d["Altitude"], float))
                    PT.append(np.asarray(d["POS_TYPE"], int))
            except Exception as e:
                print("skip", f, e, file=sys.stderr)
        if T:
            cols = [np.concatenate(x) for x in (T, LA, LO, AL, PT)]
            o = np.argsort(cols[0])
            _pos[(sat, day)] = tuple(c[o] for c in cols)
        else:
            _pos[(sat, day)] = None
    p = _pos[(sat, day)]
    if p is None:
        return np.nan, np.nan, np.nan
    T, LA, LO, AL, PT = p
    i = np.searchsorted(T, t)
    if i == 0 or i >= T.size or T[i] - T[i - 1] > 30.0 or PT[i] == 0 or PT[i - 1] == 0:
        return np.nan, np.nan, np.nan
    w = (t - T[i - 1]) / (T[i] - T[i - 1])
    lo0, lo1 = LO[i - 1], LO[i]
    if lo1 - lo0 > 180: lo1 -= 360
    if lo0 - lo1 > 180: lo1 += 360
    lon = (lo0 + w * (lo1 - lo0) + 180) % 360 - 180
    return LA[i - 1] + w * (LA[i] - LA[i - 1]), lon, (AL[i - 1] + w * (AL[i] - AL[i - 1])) / 1e3


def gc_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    c = np.sin(la1) * np.sin(la2) + np.cos(la1) * np.cos(la2) * np.cos(lo1 - lo2)
    return 6371.0 * np.arccos(np.clip(c, -1, 1))


def events(path, t0, sat):
    with fits.open(path, memmap=True) as h:
        eb = h["EBOUNDS"].data
        emin = np.asarray(eb["E_MIN"], float); emax = np.asarray(eb["E_MAX"], float)
        T, D, E = [], [], []
        for k in range(4):
            e = h[f"EVENTS{k}"].data
            t = np.asarray(e["TIME"], float) + SHIFT.get(sat, 0.0)
            sel = np.abs(t - t0) <= BKG
            t = t[sel]; pi = np.asarray(e["PI"], int)[sel]; ty = np.asarray(e["EVT_TYPE"], int)[sel]
            ok = (pi >= 1) & (pi < emin.size)
            en = np.zeros(t.size); en[ok] = emin[pi[ok] - 1]
            keep = (ty == 1) & ok & (en >= ETH)
            T.append(t[keep] - t0); D.append(np.full(int(keep.sum()), k))
            E.append(np.sqrt(emin[pi[keep] - 1] * emax[pi[keep] - 1]))
    t = np.concatenate(T); o = np.argsort(t, kind="stable")
    return t[o], np.concatenate(D)[o], np.concatenate(E)[o]


def main():
    src, dst = sys.argv[1], sys.argv[2]
    probes = list(csv.DictReader(open(src)))
    # 可选分片：<分片号> <分片数>，按日期分（同一天的探针落在同一片，过境索引只建一次）
    part, nparts = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    cols = ["probe", "src", "t_ref_utc", "src_lon", "src_lat", "sat", "file", "pos_valid", "grid_lon", "grid_lat",
            "grid_alt_km", "dist_km", "bkg_rate", "n_pm10ms", "n_pm1ms", "mu_pm1ms", "events_us_det_keV"]
    n_cov = n_out = 0
    with open(dst, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for i, p in enumerate(probes):
            t0 = met(p["t_ref_utc"])
            day = (REF + dt.timedelta(seconds=t0)).strftime("%Y/%m/%d")
            if int(day.replace("/", "")) % nparts != part:
                continue
            for sat in SATS:
                hit = [x for x in pass_index(sat, day) if x[1] + BKG <= t0 <= x[2] - BKG]
                if not hit:
                    continue
                n_cov += 1
                la, lo, al = position(sat, day, t0)
                valid = np.isfinite(la)
                dist = gc_km(la, lo, float(p["src_lat"]), float(p["src_lon"])) if valid else np.nan
                if valid and dist > MAX_KM:
                    continue
                t, d, e = events(hit[0][0], t0, sat)
                side = (np.abs(t) > EXCL) & (np.abs(t) <= BKG)
                rate = side.sum() / (2 * (BKG - EXCL))
                inw = np.abs(t) <= HALF
                evs = ";".join("%.1f:%d:%.0f" % (tt * 1e6, dd, ee) for tt, dd, ee in zip(t[inw], d[inw], e[inw]))
                w.writerow([i, p["src"], p["t_ref_utc"], p["src_lon"], p["src_lat"], sat, os.path.basename(hit[0][0]),
                            int(valid), "%.3f" % lo, "%.3f" % la, "%.1f" % al, "%.0f" % dist, "%.1f" % rate,
                            int(inw.sum()), int((np.abs(t) <= 1e-3).sum()), "%.3f" % (rate * 2e-3), evs])
                n_out += 1
                f.flush()
            if i % 200 == 0:
                print("probe", i, "covered", n_cov, "written", n_out, flush=True)
    print("done probes", len(probes), "covered (sat x probe)", n_cov, "written", n_out)


if __name__ == "__main__":
    main()
