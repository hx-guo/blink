"""SVOM/GRM input for test_multi.sh, made from HXMT/HE products.

    make_cross_test_data.py DATA_DIR

For every TGF seen by both satellites (times and positions of SVOM as found in its own data), the
HXMT candidate nearest in time is copied with the SVOM time, position and name. One HXMT event is
also copied to a satellite 12 000 km away: a cosmic burst, which must not share the name.
expected_pairs.csv lists what the registry has to do with each.
"""
import copy, csv, glob, json, os, sys
from datetime import datetime, timedelta, timezone

data = sys.argv[1]
# HXMT start; HXMT time minus SVOM time (ms); SVOM longitude, latitude (deg), altitude (km); same TGF
PAIRS = [
    ('2025-01-04T14:07:08.440049946', -0.526592, 123.0727, -21.9058, 632.8, 1),
    ('2025-09-11T13:13:01.581077933', 0.15744, -85.2211, 14.0246, 616.6, 1),
    ('2026-03-27T10:50:36.235029995', -0.739328, 125.0090, -10.0512, 618.5, 1),
    ('2026-03-27T12:23:38.503877937', -0.062208, 88.5641, -3.2418, 618.1, 1),
    ('2026-03-30T09:49:24.808105111', 0.328192, 103.9650, -2.1188, 619.7, 1),
]


def parse(s):
    s = s.rstrip('Z')
    head, _, frac = s.partition('.')
    t = datetime.strptime(head, '%Y-%m-%dT%H:%M:%S').replace(tzinfo=timezone.utc)
    return int(t.timestamp()) * 10**9 + int((frac + '0' * 9)[:9])


def text(ns):
    t = datetime.fromtimestamp(ns // 10**9, timezone.utc)
    return t.strftime('%Y-%m-%dT%H:%M:%S') + f'.{ns % 10**9:09d}Z'


def shifted(x, dt_ns, keys):
    x = copy.deepcopy(x)
    for k in keys:
        if x.get(k):
            x[k] = text(parse(x[k]) + dt_ns)
    x['instrument'] = 'SVOM/GRM'
    return x


def product(slug, day, kind):
    return f'{data}/{slug}/{day[:4]}/{day[5:7]}/{day.replace("-", "")}_{kind}.json'


pairs = list(PAIRS)
expected, signals, vets = [], {}, {}
used = set()


def add(day, s, vet, dt_ms, place, same):
    dt_ns = -round(dt_ms * 1e6)
    b = shifted(s, dt_ns, ('start', 'stop'))
    b['position'] = {'longitude': place[0], 'latitude': place[1], 'altitude': place[2] * 1000}
    v = shifted(vet, dt_ns, ('start', 'stop'))
    if v.get('light_curve'):
        v['light_curve'] = shifted(v['light_curve'], dt_ns, ('peak',))
        del v['light_curve']['instrument']
    b.pop('acd', None)
    v.pop('acd', None)
    v.pop('electron_beam', None)
    signals.setdefault(day, []).append(b)
    vets.setdefault(day, []).append(v)
    expected.append((s['start'], b['start'], same))


for start, dt_ms, *place, same in pairs:
    day = start[:10]
    sig = json.load(open(product('Insight-HXMT_HE', day, 'signals')))
    vet = {v['start']: v for v in json.load(open(product('Insight-HXMT_HE', day, 'vet')))}
    s = min(sig, key=lambda x: abs(parse(x['start']) - parse(start)))
    if abs(parse(s['start']) - parse(start)) > 5_000_000 or s['start'] not in vet:
        sys.exit(f'no vetted HXMT candidate at {start}')
    used.add(s['start'])
    add(day, s, vet[s['start']], dt_ms, place, same)

# the far satellite: another significant event, 120 degrees of longitude away, 0.5 ms later
for day in sorted(signals):
    vet = {v['start']: v for v in json.load(open(product('Insight-HXMT_HE', day, 'vet')))}
    for s in json.load(open(product('Insight-HXMT_HE', day, 'signals'))):
        v = vet.get(s['start'])
        if v and s['start'] not in used and s['false_positive_per_year'] < 1e-5 and not v['grb']['flagged']:
            lon = (s['position']['longitude'] + 120 + 180) % 360 - 180
            add(day, s, v, -0.5, (lon, s['position']['latitude'], 620.0), 0)
            break
    else:
        continue
    break
else:
    sys.exit('no event for the far pair')

for path in glob.glob(f'{data}/Insight-HXMT_HE/*/*/*_hours.json'):
    out = path.replace('Insight-HXMT_HE', 'SVOM_GRM')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    h = json.load(open(path))
    day = h['date']
    mine = sorted(signals.get(day, []), key=lambda x: x['start'])
    h['instrument'] = 'SVOM/GRM'
    h['n_signals'] = len(mine)
    json.dump(h, open(out, 'w'))
    json.dump(mine, open(out.replace('_hours', '_signals'), 'w'))
    json.dump(sorted(vets.get(day, []), key=lambda x: x['start']), open(out.replace('_hours', '_vet'), 'w'))
with open(f'{data}/SVOM_GRM/expected_pairs.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(('hxmt_start', 'svom_start', 'same'))
    w.writerows(expected)
print(f'{len(expected)} pairs')
