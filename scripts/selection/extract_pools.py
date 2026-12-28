"""Flatten candidate pools into one npz per instrument for the purity calibration.

    python extract_pools.py hxmt  POOL_CSV GRB_REMOVED_CSV OUT.npz
    python extract_pools.py tgfs  TGFS_JSON OUT.npz [VETO_LIST | VET_CSV]     (blink wwlln output: GBM, SVOM)
    python extract_pools.py flat  POOL_CSV OUT.npz                  (start,fa,count,dur_s,mean,lat,lon,assoc,coinc,cover,train,z,burst,pair,gap)
    python extract_pools.py acd   TGFS_JSON OUT.npy                 (HXMT anticoincidence counts, for checks.py)
    (GECAM: extract_gecam.py)

Columns: t (unix s of the start), fa (nominal, 1/yr, P(X >= k)), n, dur (best window, s), rate (background
counts/s = mean/dur), lat, lon, assoc, coinc, cover (inside the WWLLN data), veto (train / burst vetoes).
With VET_CSV (start, ..., z): candidates with Z > 5 and all others within 1 s of one are vetoed; z (nan: not
vetted, inf: vetted without a value) and train are kept.
"""
import calendar, csv, json, re, sys
import numpy as np


def unix(s):
    s = s.rstrip('Z')
    b, _, f = s.partition('.')
    d, h = b.split('T')
    y, m, dd = map(int, d.split('-'))
    hh, mm, ss = map(int, h.split(':'))
    return calendar.timegm((y, m, dd, hh, mm, ss)) + float('0.' + (f or '0'))


def save(out, rows, **extra):
    names = ['t', 'fa', 'n', 'dur', 'mean', 'lat', 'lon', 'assoc', 'coinc', 'cover', 'veto']
    a = np.array(rows, float)
    a = a[np.argsort(a[:, 0])]
    d = {k: a[:, i] for i, k in enumerate(names)}
    for k in ('assoc', 'cover', 'veto'):
        d[k] = d[k].astype(bool)
    d['rate'] = d['mean'] / d['dur']
    np.savez_compressed(out, **d, **extra)
    print(f"{out}: {len(a)} candidates, vetoed {d['veto'].sum()}, in WWLLN coverage {d['cover'].sum()}, "
          f"fa max {d['fa'].max():.3g}, rate 5/50/95% {np.percentile(d['rate'], [5, 50, 95]).round()}")


def main():
    kind = sys.argv[1]
    if kind == 'hxmt':
        grb = [unix(r['start']) for r in csv.DictReader(open(sys.argv[3]))]
        rows = []
        for r in csv.DictReader(open(sys.argv[2])):
            t = unix(r['start'])
            v = r['train'] != '0' or any(abs(t - g) < 1e-6 for g in grb)
            rows.append((t, float(r['fa']), float(r['n']), float(r['t']), float(r['lam']), float(r['lat']),
                         float(r['lon']), r['assoc'] != '0', float(r['coinc']), 1, v))
        save(sys.argv[4], rows)
    elif kind == 'tgfs':
        veto, z = set(), {}
        if len(sys.argv) > 4 and sys.argv[4].endswith('.csv'):
            z = {r['start']: float(r['z'] or 'inf') for r in csv.DictReader(open(sys.argv[4]))}
        elif len(sys.argv) > 4:
            veto = {l.split()[1] for l in open(sys.argv[4]) if l.strip().startswith('vetoed 2')}
        rows, zs, pool = [], [], json.load(open(sys.argv[2]))
        bursts = np.array([unix(k) for k, v in z.items() if 5 < v < np.inf])
        for x in sorted(pool, key=lambda x: unix(x['signal']['start'])):
            s, l = x['signal'], x['lightning']
            p = s.get('position') or {}
            t = unix(s['start'])
            burst = len(bursts) > 0 and np.abs(bursts - t).min() < 1
            zs.append((z.get(s['start'], np.nan), x['train']['is_train']))
            rows.append((t, s['false_positive_per_year'], s['count'], s['bin_size_best'], s['mean'],
                         p.get('latitude', np.nan), p.get('longitude', np.nan), bool(l.get('associated')),
                         l.get('coincidence_probability') or 0.0, bool(l.get('in_coverage', True)),
                         bool(x['train']['is_train']) or s['start'] in veto or burst))
        save(sys.argv[3], rows, **({'z': np.array(zs)[:, 0], 'train': np.array(zs)[:, 1] > 0} if z else {}))
    elif kind == 'flat':
        # every candidate flagged, none removed upstream; no Z (gap in the background): out as well
        R = sorted(csv.DictReader(open(sys.argv[2])), key=lambda r: unix(r['start']))
        bad = sum(r.get('vetted', '1') != '1' or any(r[k] not in ('0', '1') for k in ('train', 'burst', 'pair', 'gap', 'assoc', 'cover')) for r in R)
        if bad:
            sys.exit(f'{bad} of {len(R)} rows not vetted or with an empty flag')
        f = {k: np.array([r[k] == '1' for r in R]) for k in ('train', 'burst', 'pair', 'gap')}
        f['noz'] = np.array([r['z'] in ('', 'nan') for r in R])
        print({k: int(v.sum()) for k, v in f.items()})
        veto = np.any(list(f.values()), axis=0)
        save(sys.argv[3], [(unix(r['start']), *(float(r[k]) for k in ('fa', 'count', 'dur_s', 'mean', 'lat', 'lon')), r['assoc'] == '1',
                            float(r['coinc'] or 0), r['cover'] == '1', v) for r, v in zip(R, veto)], **f)
    elif kind == 'acd':
        # n, n_acd, n_acd_multi, n_bg, n_acd_bg of every candidate, in file order (the file is too big for json.load here)
        rx = re.compile(rb'"acd": \{"n": (\d+), "n_acd": (\d+), "n_acd_multi": (\d+), "n_bg": (\d+), "n_acd_bg": (\d+)')
        out, tail = [], b''
        with open(sys.argv[2], 'rb') as f:
            while block := f.read(1 << 24):
                buf, end = tail + block, 0
                for m in rx.finditer(buf):
                    out.append([int(x) for x in m.groups()])
                    end = m.end()
                tail = buf[max(end, len(buf) - 400):]
        np.save(sys.argv[3], np.array(out))


if __name__ == "__main__":
    main()
