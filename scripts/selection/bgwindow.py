"""Blind spot of the burst rule: emission inside its own background windows, 0.5-2 s from the candidate.

    python bgwindow.py LIST_CSV OUT_CSV PROCESSES       LIST_CSV: inst,kind,name,start[,dur]   (start: UTC)
inst: GBM, SVOM, GECAM-A/B/C, GRID-03B on the IHEP cluster; GRID-11B/14B on the GRID server.

Rule (selection.md, section 11; written before any candidate was looked at). Relative to the candidate start:
  near windows [-2,-0.5) and [0.5,2) s; far windows of the same length, three on each side: 5.5-10 s
  count of a window = its 50 ms bins without the 3 highest (up to 3 neighbouring TGFs do not count)
  expected near count E: straight line through the 6 far windows; variance V = max(E, scatter of the far
  windows about the line) x (1 + leverage)
  flagged: in either near window  count - E > 5 sqrt(V)  and  count - E > 0.10 E,
           and with several groups the largest share of the excess < 0.6 (as in the present rule)
  no verdict: an empty stretch longer than max(10 ms, 20 expected counts) in any of the windows
z_old is the present rule on the same events (search selection; GECAM without the high/low-gain pairing).
"""
import csv, datetime as D, functools, glob, os, re, sys, types
from multiprocessing import Pool
import numpy as np
from scipy.stats import norm, poisson

NEAR = (-2.0, 0.5)
FAR = (-10.0, -8.5, -7.0, 5.5, 7.0, 8.5)
LEN, BIN, DROP, NSIG, FRAC, SHARE = 1.5, 0.05, 3, 5.0, 0.10, 0.6
R = '/scratchfs2/gecam/guohx/round2612/'
EPOCH = {'GBM': D.datetime(2001, 1, 1), 'SVOM': D.datetime(2017, 1, 1)}
LEAPS = [D.datetime(*x) for x in ((2006, 1, 1), (2009, 1, 1), (2012, 7, 1), (2015, 7, 1), (2017, 1, 1))]


def split(iso):
    a, _, f = iso.rstrip('Z').partition('.')
    return D.datetime.strptime(a, '%Y-%m-%dT%H:%M:%S'), float('0.' + f) if f else 0.0


def longest_gap(t, lo, hi):
    return np.diff(np.concatenate([[lo], t, [hi]])).max()


def old_z(t, stop):
    n = L = gap = 0
    for lo in NEAR:
        x = t[(t >= lo) & (t < lo + LEN)]
        n, L, gap = n + len(x), L + LEN, max(gap, longest_gap(x, lo, lo + LEN))
    if n == 0 or gap > max(.01, 20 * L / n):
        return np.nan
    m = (t >= -.1) & (t < .3) & ~((t >= -.001) & (t <= stop + .001))
    p = poisson.sf(m.sum() - 1, n / L * (.4 - stop - .002))
    return -norm.ppf(min(max(p, 1e-300), 1 - 1.1e-16))


def judge(t, g, stop=0.0):
    """t: s from the candidate start, sorted; g: group. -> old z, verdict, larger near excess, its sigma, fraction, share"""
    z = old_z(t, stop)
    ng = int(g.max()) + 1 if len(g) else 1
    rate = ((t >= -10) & (t < 10)).sum() / 20
    H, gap = {}, 0
    for lo in FAR + NEAR:
        m = (t >= lo) & (t < lo + LEN)
        gap = max(gap, longest_gap(t[m], lo, lo + LEN))
        h = np.zeros((ng, int(LEN / BIN + .5)), int)
        np.add.at(h, (g[m], np.minimum(((t[m] - lo) / BIN).astype(int), h.shape[1] - 1)), 1)
        H[lo] = h[:, np.argsort(h.sum(0), kind='stable')[:-DROP]].sum(1)     # the same bins go in every group
    if rate == 0 or gap > max(.01, 20 / rate):
        return z, 'none', np.nan, np.nan, np.nan, np.nan, rate
    x = np.array(FAR) + LEN / 2
    A = np.c_[np.ones(6), x]
    C = np.linalg.inv(A.T @ A)
    Y = np.array([H[lo] for lo in FAR], float)
    B = C @ A.T @ Y
    y = Y.sum(1)
    s2 = ((y - A @ B.sum(1)) ** 2).sum() / 4
    best = None
    for lo in NEAR:
        a = np.array([1, lo + LEN / 2])
        eg = a @ B
        E = max(eg.sum(), 1.0)
        ex = H[lo].sum() - E
        sig = ex / np.sqrt(max(E, s2) * (1 + a @ C @ a))
        share = (H[lo] - eg).max() / max(ex, 1.0)
        f = sig > NSIG and ex > FRAC * E and (ng == 1 or share < SHARE)
        if best is None or (f, sig) > (best[0], best[2]):
            best = (f, ex, sig, ex / E, share)
    return (z, 'burst' if best[0] else 'ok') + best[1:] + (rate,)


# ---- events within 10.1 s of a time: t (s, sorted, relative) and group ----
REACH = 10.1


def join(parts):
    parts = [p for p in parts if p is not None and len(p[0])]
    if not parts:
        return None
    t, g = (np.concatenate(x) for x in zip(*parts))
    o = np.argsort(t, kind='stable')
    return t[o], g[o]


@functools.lru_cache(maxsize=3)
def gbm_hour(h):
    from astropy.io import fits
    u = EPOCH['GBM'] + D.timedelta(hours=h)      # UTC hour
    out = []
    for unit in ('b0', 'b1'):
        ymd, f = u.strftime('%y%m%d'), []
        for root in ('/hxmtfs/data/Fermi_GBM', '/scratchfs2/gecam/guohx/team2610/gbm/gbm_extra'):
            for d in (u.strftime('%Y/%m/%d/current'), f'{u:%Y}/{ymd}/tte', f'{u:%Y/%m}/{ymd}/tte', f'BGO/{u:%Y}/{ymd}'):
                f = f or sorted(glob.glob(f'{root}/{d}/glg_tte_{unit}_{ymd}_{u:%H}z_v*'))
        if not f:
            continue
        with fits.open(f[-1]) as x:
            t, c = np.asarray(x['EVENTS'].data['TIME'], float), np.asarray(x['EVENTS'].data['PHA'])
        out.append(np.sort(t[(c > 0) & (c < 127)]))
    return np.sort(np.concatenate(out)) if out else np.array([])


def gbm(iso):
    b, f = split(iso)
    m = (b - EPOCH['GBM']).total_seconds() + sum(b >= l for l in LEAPS)
    u = (b - EPOCH['GBM']).total_seconds() + f
    p, end = [], -np.inf                       # hourly files overlap (about 115 s before and 5 s after the hour)
    for h in sorted({int((u - REACH) // 3600), int((u + REACH) // 3600)}):
        t = gbm_hour(h)
        i = max(np.searchsorted(t, m + f - REACH), np.searchsorted(t, end, 'right'))
        j = max(i, np.searchsorted(t, m + f + REACH))
        end = t[-1] if len(t) else end
        p.append(((t[i:j] - m) - f, np.zeros(j - i, int)))
    return join(p)


@functools.lru_cache(maxsize=3)
def svom_hour(h):
    ee = types.ModuleType('ee')
    exec(open(R + 'svom/ee.py').read().split('\ndef main')[0], ee.__dict__)
    d = ee.load(h)
    return np.array([]) if d is None else d[0]


def svom(iso):
    b, f = split(iso)
    m = (b - EPOCH['SVOM']).total_seconds()
    p, end = [], -np.inf                       # a file stops about 1 s early; the next one has a 100 s lead-in
    hs = sorted({int((m + f - REACH) // 3600), int((m + f + REACH) // 3600)})
    for h in ([hs[0]] if len(hs) == 1 and (m + f + REACH) % 3600 < 3598 else [hs[0], hs[0] + 1]):
        t = svom_hour(h)
        x = t[(t > end) & (t >= m + f - REACH) & (t < m + f + REACH)]
        end = t[-1] if len(t) else end
        p.append(((x - m) - f, np.zeros(len(x), int)))
    return join(p)


def gecam(iso, sat):
    sys.path.insert(0, R + 'gecam')
    sys.dont_write_bytecode = True
    import gev
    b, f = split(iso)
    m = (b - gev.EPOCH[sat]).total_seconds()
    p = []
    for h in sorted({(b + D.timedelta(seconds=f + s)).replace(minute=0, second=0) for s in (-REACH, REACH)}):
        ha = (h - gev.EPOCH[sat]).total_seconds()
        path = gev.find(sat, 'g', h)
        if path is None:
            continue
        lo, hi, _, _ = gev.ladder(path)
        for det, tab in gev.tables(path):
            if tab is None:
                continue
            r = gev.timed(gev.cut(tab, max(m + f - REACH, ha), min(m + f + REACH, ha + 3600.)))
            r = r[(r['EVT_TYPE'] == 1) & (r['PI'] >= lo) & (r['PI'] < hi)]
            p.append(((r['TIME'].astype(float) - m) - f, np.full(len(r), gev.boards(sat, np.array([det]))[0])))
    return join(p)


@functools.lru_cache(maxsize=2)
def grid_file(path):
    from astropy.io import fits
    T, G = [], []
    with fits.open(path, memmap=False) as h:
        em = np.asarray(h['EBOUNDS'].data['E_MIN'], float)
        for i in range(4):
            x = h[f'EVENTS{i}'].data
            q = np.asarray(x['PI']).astype(int)
            k = (np.asarray(x['EVT_TYPE']) == 1) & (q >= 1) & (q < len(em)) & (em[np.clip(q - 1, 0, len(em) - 1)] >= 30)
            T.append(np.asarray(x['TIME'], float)[k]); G.append(np.full(k.sum(), i))
    return join(zip(T, G)) or (np.array([]), np.array([], int))


def grid(iso, sat):
    b, f = split(iso)
    m, k = (b - D.datetime(2018, 1, 1)).total_seconds(), b.strftime('%Y%m%d%H%M')
    fs = []
    if sat == '03B':
        for back in (0, 1):
            d = f"/gecamfs/Exchange/GSDC/missions/GRID/GRID-03B/fits7/{b - D.timedelta(days=back):%Y/%m/%d}"
            if os.path.isdir(d):
                fs += glob.glob(f'{d}/{sorted(os.listdir(d))[-1]}/*.fits')
    else:
        d = f'/data/GRID/data/GRID-{sat}/pipeline/'
        fs = [d + l for l in open(d + 'latest_evt.csv').read().split() if '_evt' in l or '.fits' in l]
    p = []
    for x in sorted(fs):
        q = re.findall(r'(?<!\d)(\d{10}|\d{12})(?=_)', os.path.basename(x))[:2]
        if len(q) == 2 and int(q[0][-10:]) - 1 <= int(k[2:]) <= int(q[1][-10:]) + 1:
            t, g = grid_file(x)
            c = np.abs(t - m - f) < REACH
            if c.any():
                p.append(((t[c] - m) - f, g[c]))
    return join(p[:1])


def events(inst, iso):
    if inst == 'GBM': return gbm(iso)
    if inst == 'SVOM': return svom(iso)
    return gecam(iso, inst[-1].lower()) if inst.startswith('GECAM') else grid(iso, inst[5:])


def one(r):
    try:
        e = events(r['inst'], r['start'])
        v = judge(*e, float(r.get('dur') or 0)) if e else (np.nan, 'nodata') + (np.nan,) * 5
    except Exception as x:
        print('ERR', r['inst'], r['start'], repr(x), flush=True)
        v = (np.nan, 'error') + (np.nan,) * 5
    return [r['inst'], r['kind'], r['name'], r['start'], '%.3f' % v[0], v[1]] + ['%.4g' % q for q in v[2:]]


def run_hour(v):
    return [one(r) for r in v]


if __name__ == '__main__':
    rows = sorted(csv.DictReader(open(sys.argv[1])), key=lambda r: (r['inst'], r['start']))
    by = {}
    for r in rows:
        by.setdefault((r['inst'], r['start'][:13]), []).append(r)      # one hour stays in one process
    with Pool(int(sys.argv[3])) as P, open(sys.argv[2], 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow('inst kind name start z_old verdict excess sigma fraction share rate'.split())
        for k, x in enumerate(P.imap_unordered(run_hour, by.values())):
            w.writerows(x)
            if k % 200 == 0:
                f.flush()
    print('DONE', len(rows))
