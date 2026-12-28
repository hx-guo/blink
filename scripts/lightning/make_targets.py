"""Target table for the optical-lightning match: one row per candidate, all instruments.

    python make_targets.py IN_DIR HXMT_V9_DIR WEB_CATALOG_CSV OUT.csv.gz

Columns: id, inst, set, t (UTC of the burst, ISO, microseconds), lon, lat (deg), alt (m), fa, count,
ww_cov (1 if the WWLLN database covers the time), ww_assoc, ww_p, stroke_t, stroke_lat, stroke_lon, train.
t is start + delay + bin_best / 2 (centre of the best window), or `peak` where the table has it.
Sets: cat = catalog, pool = other candidates of the search (trains flagged, not removed).
"""
import csv, gzip, json, sys
import numpy as np, pandas as pd



def stream(path):
    """Iterate over the objects of a one-line JSON array without loading it."""
    dec, buf, k = json.JSONDecoder(), '', 0
    with open(path) as f:
        f.read(1)  # [
        while True:
            while k < len(buf) and buf[k] in ' ,\n':
                k += 1
            try:
                o, k = dec.raw_decode(buf, k)
            except ValueError:
                more = f.read(1 << 20)
                if not more:
                    return
                buf, k = buf[k:] + more, 0
                continue
            yield o


def ts(s):
    return pd.to_datetime(s, utc=True, format='ISO8601').dt.tz_localize(None)


def peak(d):
    return ts(d.start) + pd.to_timedelta(((d.delay + d.bin_best / 2) * 1e9).round().astype('int64'), unit='ns')


def main():
    IN, V9, WEB, OUT = sys.argv[1:5]
    rows = []
    for o in stream(f'{V9}/tgfs.json'):
        s, p, l, t = o['signal'], o['signal']['position'], o['lightning'], o['train']
        rows.append((s['start'], s['delay'], s['bin_size_best'], s['count'], s['false_positive_per_year'], p['longitude'], p['latitude'],
                     p['altitude'], int(l['associated']), l['coincidence_probability'], int(t['is_train'])))
    v = pd.DataFrame(rows, columns='start delay bin_best count fa lon lat alt ww_assoc ww_p train'.split())
    del rows
    v['t'] = peak(v); v['ww_cov'] = 1; v['inst'] = 'HXMT'
    cat = set(pd.read_csv(f'{V9}/catalog_v9.csv', usecols=['start']).start)
    v['set'] = np.where(v.start.isin(cat), 'cat', 'pool')
    print('v9 pool', len(v), 'catalog', (v.set == 'cat').sum(), 'of', len(cat))
    st = pd.read_csv(f'{IN}/assoc_strokes.csv').rename(columns={'stroke_time': 'stroke_t'})
    v = v.merge(st[['start', 'stroke_t', 'stroke_lat', 'stroke_lon', 'dt_us']], on='start', how='left')

    w = pd.read_csv(WEB)
    w = w[(w.start >= '2025') & (w.status == 'final')].copy()
    n = pd.read_csv(f'{IN}/hxmt_fullrun_2025_2026.csv')
    n['t'] = peak(n); n['set'] = 'pool'
    x = np.sort(ts(n.start).values.astype('datetime64[us]').astype('int64')); y = ts(n.start).values.astype('datetime64[us]').astype('int64')
    n['train'] = ((np.searchsorted(x, y + 600_000_000, 'right') - np.searchsorted(x, y - 600_000_000) - 1) > 34).astype(int)
    a = pd.DataFrame(dict(start=w.start, t=ts(w.peak), count=w['count'], fa=w.false_positive_per_year, lon=w.longitude, lat=w.latitude,
                          alt=w.altitude_km * 1e3, set='cat', train=0))
    m = a.merge(n[['start', 't']], on='start', suffixes=('', '_n'))
    print('2025+ catalog', len(a), 'found in pool', len(m), 'max |t - peak| us', (m.t - m.t_n).abs().max())
    h = pd.concat([a, n[~n.start.isin(set(a.start))]])
    h['inst'] = 'HXMT'; h['ww_cov'] = 0

    s = pd.read_csv(f'{IN}/svom_v9a.csv')
    s['t'] = peak(s); s['inst'] = 'SVOM'; s = s.rename(columns=dict(assoc='ww_assoc', in_cov='ww_cov', coinc='ww_p'))
    d = set(pd.read_csv(f'{IN}/catalog_svom_v9a_D.csv').start)
    s['set'] = np.where(s.start.isin(d), 'cat', 'pool')
    print('svom', len(s), 'catalog', (s.set == 'cat').sum(), 'of', len(d))

    out = [v, h, s]
    for f, i in (('a2', 'GECAM-A'), ('bcat', 'GECAM-B'), ('c2', 'GECAM-C')):
        g = pd.read_csv(f'{IN}/{f}_selected.csv')
        g['t'] = ts(g.start) + pd.to_timedelta(g.bin_us / 2, unit='us')
        g['inst'] = i; g['set'] = 'cat'; g['alt'] = g.alt_km * 1e3
        print(i, len(g), 'without position', (g.alt < 0).sum())
        out.append(g[g.alt > 0].assign(ww_cov=(g.start < '2025').astype(int), ww_assoc=g.associated, ww_p=g.coincidence_probability, train=0)
                   [['start', 't', 'count', 'fa', 'lon', 'lat', 'alt', 'inst', 'set', 'ww_cov', 'ww_assoc', 'ww_p', 'train']])
    o = pd.concat(out, ignore_index=True)
    o['lon'] = (o.lon + 180) % 360 - 180
    o['id'] = np.arange(len(o))
    o['t'] = o.t.dt.strftime('%Y-%m-%dT%H:%M:%S.%f')
    o['ww_assoc'] = o.ww_assoc.fillna(0).astype(int)
    o[['id', 'inst', 'set', 'start', 't', 'lon', 'lat', 'alt', 'fa', 'count', 'ww_cov', 'ww_assoc', 'ww_p', 'stroke_t', 'stroke_lat', 'stroke_lon', 'train']].to_csv(OUT, index=False)
    print(o.groupby(['inst', 'set', o.t.str[:4], 'ww_assoc']).size().unstack(fill_value=0))


if __name__ == '__main__':
    main()
