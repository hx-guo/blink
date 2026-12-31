#!/bin/bash
# The whole chain on the days of check.txt and check2.txt, without (k0) and with (k1) the hours of run_check/. usage: check_cmp.sh ; after the gap reruns are in run_rerun/
# Same steps as exactside.sh: exact background live time, then the two sides of the background for candidates next to a gap.
cd /scratchfs2/gecam/guohx/round2612/gecam; export PYTHONDONTWRITEBYTECODE=1; PY=/scratchfs2/gecam/guohx/venv/bin/python; cat check.txt check2.txt > check_all.txt
for s in a b c; do awk -v i=gecam-$s '$1==i{print $2}' check_all.txt | sort -u > ana/check_days_$s.txt; done
lists() { for s in a b c; do for t in k0 k1; do E=; [ $t = k1 ] && E=run_check; EXTRA_PATCH=$E LIST=ana/${t}_list_$s.csv.gz $PY sel.py $s x 0 1 ana/check_days_$s.txt || echo "list $s $t FAILED"; done; done
  for t in k0 k1; do for s in a b c; do zcat ana/${t}_list_$s.csv.gz; done; done | awk 'NR==1 || !/^inst,/' | awk '!x[$0]++' > $1; }
lists ana/k_list.csv; $PY exactlive.py ana/k_list.csv ana/exact_k.csv 4 || echo "exact FAILED"
export EXACT=ana/exact_k.csv; lists ana/k_list2.csv; $PY exactside.py ana/k_list2.csv ana/exact_k.csv ana/exact_k2.csv 4 || echo "side FAILED"; export EXACT=ana/exact_k2.csv
for s in a b c; do n=$(wc -l < ana/check_days_$s.txt)
  for t in k0 k1; do E=; [ $t = k1 ] && E=run_check
    EXTRA_PATCH=$E $PY sel.py $s ana/${t}_${s}_0 0 1 ana/check_days_$s.txt | grep exact || echo "sel $s $t FAILED"
    rm -f ana/${t}_${s}_ev_?.csv.gz; $PY chain.py $s $t 1 $n > ana/${t}_${s}_chain.txt 2>&1 || echo "chain $s $t FAILED"
    $PY ev.py $s $t 0 1 > ana/${t}_${s}_ev.log 2>&1 || echo "ev $s $t FAILED"; $PY chain.py $s $t 1 $n > ana/${t}_${s}_chain.txt 2>&1 || echo "chain $s $t FAILED"; done; done
$PY check_cmp.py; echo CHECK_CMP_DONE
