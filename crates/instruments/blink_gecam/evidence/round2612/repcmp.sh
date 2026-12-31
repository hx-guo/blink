#!/bin/bash
# The whole chain with the final rules on the days of a list of hours, before and after these hours are replaced by the bundles. usage: repcmp.sh <name> <list> <bundle.tar,...> <processes>
# Both states use hard links of the same bundles, so that running jobs do not change them. Lists every candidate of the catalogue that differs.
cd /scratchfs2/gecam/guohx/round2612/gecam; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; PY=/scratchfs2/gecam/guohx/venv/bin/python; N=$1; L=$2; B=$3; P=$4; A=${N}0; Z=${N}1
for t in $A $Z; do rm -rf snap/$t; for d in run_patch run_rerun; do mkdir -p snap/$t/$d; ln $d/bundle_*.tar snap/$t/$d/; done; done
for b in ${B//,/ }; do c=$(basename $b .tar); rm -f snap/$A/run_rerun/$c.tar snap/$Z/run_rerun/$c.tar; ln $b snap/$Z/run_rerun/bundle_zz_${c#bundle_}.tar || exit 1; done   # applied last
for s in a b c; do awk -v i=gecam-$s '$1==i{gsub("-","",$2); print $2}' $L | sort -u > ana/${N}_days_$s.txt; done
lists() { for s in a b c; do [ -s ana/${N}_days_$s.txt ] || continue; for t in $A $Z; do SNAP=snap/$t LIST=ana/${t}_list_$s.csv.gz $PY sel.py $s x 0 1 ana/${N}_days_$s.txt || echo "list $s $t FAILED" >&2; zcat ana/${t}_list_$s.csv.gz; rm ana/${t}_list_$s.csv.gz; done; done | grep "^inst,\|^gecam-" | awk 'NR==1 || !/^inst,/' | awk '!x[$0]++' > $1; }
lists ana/${N}_list.csv; $PY exactlive.py ana/${N}_list.csv ana/${N}_exact.csv $P || echo "exact FAILED"
export EXACT=ana/${N}_exact.csv; lists ana/${N}_list2.csv; $PY exactside.py ana/${N}_list2.csv ana/${N}_exact.csv ana/${N}_exact2.csv $P || echo "side FAILED"; export EXACT=ana/${N}_exact2.csv EV_PROCS=$P
for s in a b c; do n=$(wc -l < ana/${N}_days_$s.txt); [ $n = 0 ] && continue
  for t in $A $Z; do SNAP=snap/$t $PY sel.py $s ana/${t}_${s}_0 0 1 ana/${N}_days_$s.txt | grep exact || echo "sel $s $t FAILED"; rm -f ana/${t}_${s}_ev_?.csv.gz
    $PY chain.py $s $t 1 $n > ana/${t}_${s}_chain.txt 2>&1 || echo "chain $s $t FAILED"; $PY ev.py $s $t 0 1 > ana/${t}_${s}_ev.log 2>&1 || echo "ev $s $t FAILED"; $PY chain.py $s $t 1 $n > ana/${t}_${s}_chain.txt 2>&1 || echo "chain $s $t FAILED"; done; done
$PY check_cmp.py $L $A $Z; rm -r snap/$A snap/$Z; echo REPCMP_DONE $N
