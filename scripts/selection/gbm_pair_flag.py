"""Add the overflow-pair veto (gbm-pairveto: a b0/b1 overflow pair from 1 ms before the best window to its
end, pair_dt_us <= 1000) and the official-catalogue match to a GBM pool.

    python gbm_pair_flag.py POOL.npz feat2_truth.csv truth_ours.csv OUT.npz
"""
import csv, sys
import numpy as np

d = dict(np.load(sys.argv[1]))
pair, fa, met = [], [], []
for r in csv.DictReader(open(sys.argv[2])):
    x = float(r['pair_dt_us'] or 'nan')
    pair.append(x <= 1000); fa.append(float(r['fa'])); met.append(float(r['peak_met']))
cat = np.array([r['in_cat'] == '1' for r in csv.DictReader(open(sys.argv[3]))])
o = np.argsort(met)
pair, fa, cat = np.array(pair)[o], np.array(fa)[o], cat[np.argsort([float(r['peak']) for r in csv.DictReader(open(sys.argv[3]))])]
assert len(fa) == len(d['fa']) and np.allclose(fa, d['fa'], rtol=1e-3, atol=0), 'rows do not line up'
d['pair'], d['in_cat'] = pair, cat
d['veto'] = d['veto'] | pair
np.savez_compressed(sys.argv[4], **d)
print(f"{sys.argv[4]}: overflow pairs {pair.sum()}, vetoed in all {d['veto'].sum()}, in the GBM catalogue {cat.sum()}")
