"""Other-trigger windows (GRB/SGR/SFLARE/LOCLPAR...) among candidates surviving the pair veto.
args: trig.csv feat2 ww"""
import csv, sys, collections
import numpy as np

T = {r['start']: r for r in csv.DictReader(open(sys.argv[1]))}
F = list(csv.DictReader(open(sys.argv[2])))
W = {r['start']: r for r in csv.DictReader(open(sys.argv[3]))}


def f(r, k):
    try:
        return float(r[k])
    except Exception:
        return np.nan


c = collections.Counter()
ca = collections.Counter()
for r in F:
    fa = f(r, 'fa')
    pdt = f(r, 'pair_dt_us')
    if np.isfinite(pdt) and pdt <= 1000:
        continue
    t = T[r['start']]
    if not t['trig_other']:
        continue
    band = 'sig1e-5' if fa <= 1e-5 else ('1e-3' if fa <= 1e-3 else ('<=1' if fa <= 1 else '>1'))
    typ = t['trig_other'].split(':')[0]
    in_cat = t['in_cat']
    c[(typ, band, in_cat)] += 1
    ca[(typ, band, in_cat)] += int(W[r['start']]['assoc'])
for k in sorted(c):
    print(k, c[k], 'assoc', ca[k])
print('train-flagged by trigger type:', collections.Counter(T[r['start']]['trig_other'].split(':')[0] for r in F if W[r['start']]['is_train'] == '1'))
