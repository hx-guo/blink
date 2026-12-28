"""Reduce the GLM parts of glm_fetch.py to on-source and time-shifted trials.

    python glm_trials.py TARGETS.csv PARTS_DIR OUT.npz

One trial = one assumed burst time at the satellite. On-source trials (k = 0) are the candidate times; control trials
(k = 1, 2, ...) are every STEP s inside the files of the shifted blocks, away from the file edges (1 s after the
start; 6 s before the end, because a flash is stored in the file in which it ends). The light travel time from every
group (at H = 15 km, as in the WWLLN association) to the instrument is removed, so dt = t_group - t_source.
Files before the L2 change of 2018 October (no group_frame_time_offset, `tof` is nan) give times as received at the
satellite, 120-133 ms late; there the light travel time from the group to GOES is subtracted here, plus the 1.0 ms
by which later files differ from pure geometry (median of frame time - time - geometry).

Tables: view   (trial, id, block, k, sat): the satellite has data for this trial
        groups (trial, id, block, sat, dt ms, d km from the sub-satellite point, ds km from the WWLLN stroke, energy J,
                n_events, dq) with GMIN <= dt <= GMAX
        flashes(trial, id, block, sat, t0 ms, t1 ms first / last event relative to the source time, d, energy, n_groups, dq)
                overlapping [-FL, +FL]
"""
import glob, sys
import numpy as np, pandas as pd

R, C, H, STEP, GMIN, GMAX, FL = 6371.0, 299792.458, 15.0, 0.5, -60.0, 60.0, 1000.0


def dist(la0, lo0, la, lo):
    p, q = np.radians(la0), np.radians(la)
    return 2 * R * np.arcsin(np.sqrt(np.sin((q - p) / 2) ** 2 + np.cos(p) * np.cos(q) * np.sin(np.radians(lo - lo0) / 2) ** 2))


def tau(d, h):
    return np.sqrt((R + h) ** 2 + (R + H) ** 2 - 2 * (R + h) * (R + H) * np.cos(d / R)) / C


def goes_tof(slot, lat, lon):
    """Light travel time (s) from a cloud top (about 10 km) to a geostationary satellite, plus 1.0 ms (see above)."""
    c = np.cos(np.radians(lat)) * np.cos(np.radians(lon - slot)); a, b = 42164.2, 6388.0
    return np.sqrt(a * a + b * b - 2 * a * b * c) / C + 1.0e-3


def main():
    T = pd.read_csv(sys.argv[1], low_memory=False).set_index('id')
    V, G, F, nold, bad = [], [], [], 0, 0
    for fn in sorted(glob.glob(f'{sys.argv[2]}/part_[0-9][0-9][0-9][0-9].npz')):
        z = np.load(fn)
        g, f, l = z['groups'], z['flashes'], z['files']
        bad += (l['ok'] == 0).sum()
        r = T.loc[f['id']]; fd = dist(r.lat.values, r.lon.values, f['lat'], f['lon']); ft = tau(fd, r.alt.values / 1e3)
        r = T.loc[g['id']]; gd = dist(r.lat.values, r.lon.values, g['lat'], g['lon']); gt = g['t'] + tau(gd, r.alt.values / 1e3)
        gs = dist(r.stroke_lat.values.astype(float), r.stroke_lon.values.astype(float), g['lat'], g['lon'])
        key = lambda a: a['id'].astype('i8') * 400000 * 32 + (a['block'].astype('i8') + 100000) * 32 + a['sat']
        kg, kf, kl = key(g), key(f), key(l)
        og, of = np.lexsort((gt, kg)), np.argsort(kf, kind='stable')
        for u in np.unique(kl):
            m = l[kl == u]; i, b, s = int(m['id'][0]), int(m['block'][0]), int(m['sat'][0])
            if not m['ok'].all():
                continue
            a, e = np.searchsorted(kg[og], [u, u + 1]); jg = og[a:e]
            a, e = np.searchsorted(kf[of], [u, u + 1]); jf = of[a:e]
            w = m['n_flash_disk'] > 0
            if w.any() and np.isnan(m['tof'][w]).all():
                gt[jg] -= goes_tof(m['slot_lon'][0], g['lat'][jg], g['lon'][jg]); ft[jf] -= goes_tof(m['slot_lon'][0], f['lat'][jf], f['lon'][jf])
                jg = jg[np.argsort(gt[jg])]; nold += 1
            tg = gt[jg]
            if b == 0:
                tt = [0.0] if m['t0'].min() <= -1 and m['t1'].max() >= 1 else []
            else:
                n0 = np.ceil((m['t0'].min() + 1 - b) / STEP); n1 = np.floor((m['t1'].max() - 6 - b) / STEP)
                tt = b + np.arange(n0, n1 + 1) * STEP
            for x in tt:
                k = 0 if b == 0 else int(round((x - b) / STEP)) + 100
                V.append((i, b, k, s))
                a, e = np.searchsorted(tg, [x + GMIN / 1e3, x + GMAX / 1e3])
                for j in jg[a:e]:
                    G.append((i, b, k, s, (gt[j] - x) * 1e3, gd[j], gs[j], g['energy'][j], g['n_events'][j], g['dq'][j]))
                t0, t1 = (f['t0'][jf] + ft[jf] - x) * 1e3, (f['t1'][jf] + ft[jf] - x) * 1e3
                for j in np.flatnonzero((t1 >= -FL) & (t0 <= FL)):
                    q = jf[j]
                    F.append((i, b, k, s, t0[j], t1[j], fd[q], f['energy'][q], f['n_groups'][q], f['dq'][q]))
        print(fn, len(V), len(G), len(F), 'bad files', bad, 'views with uncorrected times', nold, flush=True)
    c = ['id', 'block', 'k', 'sat']
    mk = lambda x, n: pd.DataFrame(x, columns=c + n)
    out = {'view': mk(V, []), 'groups': mk(G, ['dt', 'd', 'ds', 'energy', 'n_events', 'dq']),
           'flashes': mk(F, ['t0', 't1', 'd', 'energy', 'n_groups', 'dq'])}
    np.savez_compressed(sys.argv[3], **{f'{t}_{n}': (v.astype('f4') if v.dtype == 'f8' else v.astype('i4')).values
                                        for t, d in out.items() for n, v in d.items()})


if __name__ == '__main__':
    main()
