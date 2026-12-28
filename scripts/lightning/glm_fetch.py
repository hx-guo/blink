"""GOES GLM groups around candidate times (public NOAA buckets on AWS, no account needed).

    python -I glm_fetch.py TARGETS.csv OUT_DIR [--blocks 0,-300,...] [--threads 4] [--limit N]

TARGETS needs id, t (UTC ISO), lon, lat. For every target within MAX_ANGLE (Earth-central angle) of
a sub-satellite point, the L2 LCFA files around t + block seconds are read in memory (nothing is
written but the result) and all groups within KEEP_KM of the target position are kept. Block 0 covers
[t - 2 s, t + 6 s]: LCFA assigns a flash to the file in which it ends (time offsets start at -5 s), so a
group near t may be in the next file. The other blocks (time-shifted controls) read the one file that
contains t + block. Default blocks: 0, +-60, +-120, +-300 s, +-1 d.

Output: OUT_DIR/part_NNNN.npz, one per CHUNK targets, with
  groups: id, sat, block, t (s relative to the target time, block NOT subtracted), lat, lon, energy (J),
          area (km2), n_events, flash (index into flashes), dq
  flashes: id, sat, block, t0, t1 (first, last event), lat, lon, energy, area, n_groups, dq, dist_km
  files:  id, sat, block, t0, t1 (file limits), n_flash_disk, slot_lon, tof (median of frame time - time, ms;
          nan when the file has no frame time), nav (percent navigated), ok
A target/satellite/block with no row in `files` has no data; it is not "no lightning".
Times in L2 are already corrected for the light travel time to the satellite and positions refer to
the assumed cloud-top ellipsoid (see `tof` for the check of the former).
"""
import argparse, datetime as dt, http.client, io, os, re, sys, threading
from concurrent.futures import ThreadPoolExecutor
import csv, gzip
import numpy as np, h5py

SATS = {16: (-75.2, '2018-02-13', '2025-04-08'), 17: (-137.2, '2018-08-22', '2023-01-11'),
        18: (-137.0, '2022-09-19', '2100'), 19: (-75.2, '2025-01-15', '2100')}
MAX_ANGLE, KEEP_KM, CHUNK, R = 60.0, 1000.0, 100, 6371.0
BLOCKS = [0, -60, 60, -120, 120, -300, 300, -86400, 86400]
E0 = dt.datetime(2000, 1, 1, 12)
G = [('id', 'i4'), ('sat', 'u1'), ('block', 'i4'), ('t', 'f8'), ('lat', 'f4'), ('lon', 'f4'), ('energy', 'f4'), ('area', 'f4'),
     ('n_events', 'u2'), ('flash', 'i4'), ('dq', 'u1')]
F = [('id', 'i4'), ('sat', 'u1'), ('block', 'i4'), ('t0', 'f8'), ('t1', 'f8'), ('lat', 'f4'), ('lon', 'f4'), ('energy', 'f4'),
     ('area', 'f4'), ('n_groups', 'u2'), ('dq', 'u1'), ('dist_km', 'f4')]
L = [('id', 'i4'), ('sat', 'u1'), ('block', 'i4'), ('t0', 'f8'), ('t1', 'f8'), ('n_flash_disk', 'i4'), ('slot_lon', 'f4'), ('tof', 'f4'),
     ('nav', 'f4'), ('ok', 'u1')]
local = threading.local()


def get(sat, path):
    host = f'noaa-goes{sat}.s3.amazonaws.com'
    pool = local.__dict__.setdefault('pool', {})
    for k in range(5):
        try:
            c = pool.get(host) or pool.setdefault(host, http.client.HTTPSConnection(host, timeout=40))
            c.request('GET', path)
            r = c.getresponse(); b = r.read()
            if r.status == 200:
                return b
            raise OSError(f'HTTP {r.status}')
        except (OSError, http.client.HTTPException) as e:
            pool.pop(host, None)
            err = e
    raise RuntimeError(f'{host}{path[:80]}: {err}')


def listing(sat, a, b, cache):
    """Keys of the files overlapping [a, b]."""
    out, h = [], (a - dt.timedelta(seconds=20)).replace(minute=0, second=0, microsecond=0)
    while h <= b:
        if (sat, h) not in cache:
            p = f'GLM-L2-LCFA/{h.year}/{h.timetuple().tm_yday:03d}/{h.hour:02d}/'
            x = get(sat, f'/?list-type=2&prefix={p}').decode()
            assert '<IsTruncated>true' not in x
            cache[sat, h] = [(dt.datetime.strptime(k.split('_s')[1][:13], '%Y%j%H%M%S'), k) for k in re.findall(r'<Key>([^<]*\.nc)</Key>', x)]
        out += [(s, k) for s, k in cache[sat, h] if s <= b and s + dt.timedelta(seconds=20) >= a]
        h += dt.timedelta(hours=1)
    return sorted(set(out))


def dec(f, n):
    d = f[n]; v = d[()]
    if d.attrs.get('_Unsigned') in (b'true', 'true') and v.dtype.kind == 'i':
        v = v.view(f'u{v.dtype.itemsize}')
    if 'scale_factor' in d.attrs:
        v = v * float(np.ravel(d.attrs['scale_factor'])[0]) + float(np.ravel(d.attrs['add_offset'])[0])
    if 'since' in str(d.attrs.get('units', '')):
        u = d.attrs['units'].decode()
        s = (dt.datetime.fromisoformat(u.split('since ')[1].strip()) - E0).total_seconds()
        v = v * (1e-3 if u.startswith('milli') else 1.0) + s
    return v


def dist(la0, lo0, la, lo):
    p, q = np.radians(la0), np.radians(la)
    return 2 * R * np.arcsin(np.sqrt(np.sin((q - p) / 2) ** 2 + np.cos(p) * np.cos(q) * np.sin(np.radians(lo - lo0) / 2) ** 2))


def read(raw, tid, sat, block, t, la0, lo0):
    ts = (t - E0).total_seconds()
    with h5py.File(io.BytesIO(raw)) as f:
        b = f['product_time_bounds'][()] - ts
        slot = float(f['nominal_satellite_subpoint_lon'][()]); nav = float(f['percent_navigated_L1b_events'][()])
        nf, ng = f['flash_id'].shape[0], f['group_id'].shape[0]
        tof = np.nan
        if ng and 'group_frame_time_offset' in f:
            tof = float(np.median(dec(f, 'group_frame_time_offset') - dec(f, 'group_time_offset'))) * 1e3
        fl = np.array([(tid, sat, block, b[0], b[1], nf, slot, tof, nav, 1)], L)
        if not ng or not nf:
            return np.empty(0, G), np.empty(0, F), fl
        la, lo = dec(f, 'group_lat'), dec(f, 'group_lon')
        m = dist(la0, lo0, la, lo) <= KEEP_KM
        gid = dec(f, 'group_id')
        o = np.argsort(gid)
        nev = np.bincount(o[np.searchsorted(gid[o], dec(f, 'event_parent_group_id')).clip(0, ng - 1)], minlength=ng)
        fid = dec(f, 'flash_id'); pf = dec(f, 'group_parent_flash_id').astype(fid.dtype)
        of = np.argsort(fid); fi = of[np.searchsorted(fid[of], pf).clip(0, nf - 1)]
        use = np.unique(fi[m]); new = np.full(nf, -1); new[use] = np.arange(len(use))
        g = np.zeros(m.sum(), G)
        g['id'], g['sat'], g['block'] = tid, sat, block
        g['t'] = dec(f, 'group_time_offset')[m] - ts
        g['lat'], g['lon'], g['energy'], g['area'] = la[m], lo[m], dec(f, 'group_energy')[m], dec(f, 'group_area')[m] / 1e6
        g['n_events'], g['flash'], g['dq'] = nev[m], new[fi[m]], dec(f, 'group_quality_flag')[m]
        h = np.zeros(len(use), F)
        h['id'], h['sat'], h['block'] = tid, sat, block
        h['t0'], h['t1'] = dec(f, 'flash_time_offset_of_first_event')[use] - ts, dec(f, 'flash_time_offset_of_last_event')[use] - ts
        h['lat'], h['lon'] = dec(f, 'flash_lat')[use], dec(f, 'flash_lon')[use]
        h['energy'], h['area'] = dec(f, 'flash_energy')[use], dec(f, 'flash_area')[use] / 1e6
        h['n_groups'], h['dq'] = np.bincount(fi, minlength=nf)[use], dec(f, 'flash_quality_flag')[use]
        h['dist_km'] = dist(la0, lo0, h['lat'], h['lon'])
    return g, h, fl


def one(r, blocks):
    t, la, lo, tid = dt.datetime.fromisoformat(r['t'][:26]), float(r['lat']), float(r['lon']), int(r['id'])
    gs, fs, ls, cache = [], [], [], {}
    for sat, (slon, d0, d1) in SATS.items():
        if not d0 <= r['t'][:10] <= d1 or dist(la, lo, 0.0, slon) > np.radians(MAX_ANGLE) * R:
            continue
        for blk in blocks:
            c = t + dt.timedelta(seconds=blk)
            if blk == 0:
                ks = listing(sat, c - dt.timedelta(seconds=2), c + dt.timedelta(seconds=6), cache)
            else:
                ks = listing(sat, c, c, cache)[:1]
            for s, k in ks:
                raw = get(sat, '/' + k)
                try:
                    g, h, l = read(raw, tid, sat, blk, t, la, lo)
                except (OSError, KeyError, ValueError) as e:
                    print('bad file', k, repr(e)[:120], file=sys.stderr, flush=True)
                    x = (s - t).total_seconds()
                    ls.append(np.array([(tid, sat, blk, x, x + 20, 0, np.nan, np.nan, np.nan, 0)], L)); continue
                g['flash'] += sum(map(len, fs))
                gs.append(g); fs.append(h); ls.append(l)
    return gs, fs, ls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('targets'); ap.add_argument('out')
    ap.add_argument('--blocks', default=','.join(map(str, BLOCKS))); ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    blocks = [int(x) for x in a.blocks.split(',')]
    op = gzip.open if a.targets.endswith('gz') else open
    with op(a.targets, 'rt') as f:
        rows = [r for r in csv.DictReader(f)
                if any(d0 <= r['t'][:10] <= d1 and dist(float(r['lat']), float(r['lon']), 0.0, s) <= np.radians(MAX_ANGLE) * R
                       for s, d0, d1 in SATS.values())][:a.limit]
    print(len(rows), 'targets in view', flush=True)
    os.makedirs(a.out, exist_ok=True)
    with ThreadPoolExecutor(a.threads) as ex:
        for i in range(0, len(rows), CHUNK):
            fn = f'{a.out}/part_{i // CHUNK:04d}.npz'
            if os.path.exists(fn):
                continue
            res = list(ex.map(lambda r: one(r, blocks), rows[i:i + CHUNK]))
            n, G1, F1, L1 = 0, [], [], []
            for g, h, l in res:
                for x in g:
                    x['flash'] += n
                G1 += g; F1 += h; L1 += l; n += sum(map(len, h))
            cat = lambda x, d: np.concatenate(x) if x else np.empty(0, d)
            np.savez_compressed(fn + '.tmp.npz', groups=cat(G1, G), flashes=cat(F1, F), files=cat(L1, L),
                                targets=np.array([int(r['id']) for r in rows[i:i + CHUNK]]), blocks=np.array(blocks))
            os.replace(fn + '.tmp.npz', fn)
            print(fn, len(L1), 'files', sum(map(len, G1)), 'groups', flush=True)


if __name__ == '__main__':
    main()
