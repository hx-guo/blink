"""Candidate table of the frozen Fermi/GBM run, from its monthly tars (standard library only; runs on the cluster).

    python3 gbm_pool_extract.py MONTHS_DIR DAYS.txt FIRST LAST > pool.csv.gz        (FIRST, LAST: YYYY-MM)

Refuses to write a table unless every day of DAYS.txt in the range has its `_done` mark. `start` is copied as it is.
"""
import csv, glob, gzip, io, json, os, re, sys, tarfile

os.nice(15)
d, days, first, last = sys.argv[1:5]
want = {x.strip() for x in open(days) if first <= x[:7] <= last}
got, rows = set(), []
for f in sorted(glob.glob(d + '/????-??.tar')):
    if not first <= os.path.basename(f)[:7] <= last:
        continue
    with tarfile.open(f) as t:
        for m in t:
            n = os.path.basename(m.name); k = re.match(r'(\d{4})-?(\d\d)-?(\d\d)', n)
            if n.endswith('_done') and k:
                got.add('-'.join(k.groups()))
            if n.endswith('_signals.json'):
                for s in json.load(t.extractfile(m)):
                    p = s['position']
                    rows.append([s['start'], s['stop'], s['delay'], s['bin_size_best'], s['count'], s['mean'], s['false_positive_per_year'],
                                 p['longitude'], p['latitude'], p['altitude']])
miss = sorted(want - got)
print('days wanted', len(want), 'done', len(want & got), 'candidates', len(rows), 'missing', miss[:3], file=sys.stderr)
if miss and '--partial' not in sys.argv:
    sys.exit('incomplete: %d days missing' % len(miss))
b = io.StringIO(); w = csv.writer(b)
w.writerow('start stop delay bin_best count mean fa lon lat alt'.split()); w.writerows(rows)
sys.stdout.buffer.write(gzip.compress(b.getvalue().encode()))
