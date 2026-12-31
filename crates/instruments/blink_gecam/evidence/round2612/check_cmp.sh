#!/bin/bash
# The whole chain on the days of check.txt, without (k0) and with (k1) the hours of run_check/. usage: check_cmp.sh ; after the gap reruns are in run_rerun/
cd /scratchfs2/gecam/guohx/round2612/gecam; export PYTHONDONTWRITEBYTECODE=1; PY=/scratchfs2/gecam/guohx/venv/bin/python
for s in a b c; do
  awk -v i=gecam-$s '$1==i{print $2}' check.txt > ana/check_days_$s.txt; n=$(wc -l < ana/check_days_$s.txt)
  for t in k0 k1; do E=; [ $t = k1 ] && E=run_check
    EXTRA_PATCH=$E $PY sel.py $s ana/${t}_${s}_0 0 1 ana/check_days_$s.txt > /dev/null || echo "sel $s $t FAILED"
    rm -f ana/${t}_${s}_ev_?.csv.gz; $PY chain.py $s $t 1 $n > ana/${t}_${s}_chain.txt 2>&1 || echo "chain $s $t FAILED"
    $PY ev.py $s $t 0 1 > ana/${t}_${s}_ev.log 2>&1 || echo "ev $s $t FAILED"; $PY chain.py $s $t 1 $n > ana/${t}_${s}_chain.txt 2>&1 || echo "chain $s $t FAILED"; done; done
$PY check_cmp.py; echo CHECK_CMP_DONE
