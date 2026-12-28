"""GBM pool table of the gbm line -> input of gbm_targets.py, for the years with GLM data; checked against the numbers they give.

    python gbm_pool_read.py pool_v1.csv OUT.csv.gz N_CANDIDATES N_DAYS_WITH_CANDIDATES [FIRST LAST]

FIRST, LAST: YYYY-MM-DD, both included (default 2018-01-01 2020-12-31). The counts are those with f_a <= 20 in this range.
Stops if a count differs, a column is missing, a start time is repeated or a needed value is empty. `start` is copied as it is.
The number of days searched cannot be seen in a candidate table; it has to be compared by hand with the gbm line's list.
"""
import sys
import pandas as pd

NAMES = {'false_positive_per_year': 'fa', 'longitude': 'lon', 'latitude': 'lat', 'altitude': 'alt', 'bin_size_best': 'bin_best',
         'delay_s': 'delay', 'dur_s': 'bin_best', 'altitude_m': 'alt'}


def main():
    src, out, n, nd = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    first, last = sys.argv[5:7] if len(sys.argv) > 5 else ('2018-01-01', '2020-12-31')
    t = pd.read_csv(src, low_memory=False)
    t = t.rename(columns={a: b for a, b in NAMES.items() if b not in t.columns})
    if 'peak' in t and 'delay' not in t:  # peak_time = start + delay + bin_best / 2
        t['delay'] = (pd.to_datetime(t.peak, utc=True, format='ISO8601') - pd.to_datetime(t.start, utc=True, format='ISO8601')).dt.total_seconds()
        t['bin_best'] = 0.0
    c = ['start', 'delay', 'bin_best', 'count', 'fa', 'lon', 'lat', 'alt']
    miss = [x for x in c if x not in t]
    if miss:
        sys.exit(f'missing columns {miss}; the table has {list(t.columns)}')
    d = t.start.str[:10]
    t = t[(d >= first) & (d <= last) & (t.fa <= 20)]
    days = t.start.str[:10].nunique()
    print(f'{first}..{last}: {len(t)} candidates on {days} days; expected {n} on {nd}')
    bad = []
    if (len(t), days) != (n, nd):
        bad.append('counts differ')
    if t.start.duplicated().any():
        bad.append(f'{t.start.duplicated().sum()} repeated start times')
    if t[c].isna().any().any():
        bad.append(f'empty values {t[c].isna().sum()[lambda x: x > 0].to_dict()}')
    if len(t) and not t.alt.between(3e5, 7e5).all():
        bad.append('altitude not in metres or not in orbit')
    if bad:
        sys.exit('; '.join(bad))
    t[c].to_csv(out, index=False)


if __name__ == '__main__':
    main()
