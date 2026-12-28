#!/bin/bash
# $1 worker: rates 100 400 1000 c/s, 500 h each per worker
R=/scratchfs2/gecam/guohx/round2612/grid; T=$(mktemp -d /tmp/gridnull.XXXX) || exit 1; trap "rm -rf $T" EXIT; cd $T; exec > $R/logs/null_$1.txt 2>&1
for r in 100 400 1000; do $R/poisson_null_grid $r 500 $(( (r*100+$1)*1000 )) > n_${r}.csv; echo "$r $(wc -l < n_$r.csv)"; done
tar czf $R/out/null_$1.tgz n_*.csv; echo DONE
