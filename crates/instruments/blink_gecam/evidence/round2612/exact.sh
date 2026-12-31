#!/bin/bash
# Exact background live time (gecam.md section 13): list the candidates, read the events, chain without (<tag>0) and with (<tag>1) it, compare.
# usage: exact.sh <tag> <processes>; the days are fixed on the first run in ana/<tag>_days_<sat>.txt
cd /scratchfs2/gecam/guohx/round2612/gecam; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; PY=/scratchfs2/gecam/guohx/venv/bin/python; T=$1; P=$2
[ -s ana/${T}_days_c.txt ] || $PY exactdays.py $T || exit 1
sh="a:0:2 a:1:2 b:0:8 b:1:8 b:2:8 b:3:8 b:4:8 b:5:8 b:6:8 b:7:8 c:0:4 c:1:4 c:2:4 c:3:4"; export PY T BUNDLES=ana/${T}_bundles.txt
echo $sh | tr ' ' '\n' | xargs -P $P -I{} bash -c 'IFS=: read s i n <<< {}; LIST=ana/${T}_list_${s}_$i.csv.gz $PY sel.py $s x $i $n ana/${T}_days_$s.txt' || { echo LIST FAILED; exit 1; }
for f in ana/${T}_list_?_?.csv.gz; do zcat $f; done | awk 'NR==1 || !/^inst,/' > ana/${T}_list.csv; date
$PY exactlive.py ana/${T}_list.csv ana/exact.csv $P || { echo EXACT FAILED; exit 1; }; date
echo $sh | tr ' ' '\n' | xargs -P $P -I{} bash -c 'IFS=: read s i n <<< {}; $PY sel.py $s ana/${T}0_${s}_$i $i $n ana/${T}_days_$s.txt; EXACT=ana/exact.csv $PY sel.py $s ana/${T}1_${s}_$i $i $n ana/${T}_days_$s.txt' || { echo SEL FAILED; exit 1; }
for t in ${T}0 ${T}1; do for x in "a 2" "b 8" "c 4"; do set -- $x; n=$(wc -l < ana/${T}_days_$1.txt); rm -f ana/${t}_$1_ev_?.csv.gz
  $PY chain.py $1 $t $2 $n > ana/${t}_$1_chain.txt 2>&1 || echo "chain $1 $t FAILED"; $PY ev.py $1 $t 0 1 > ana/${t}_$1_ev.log 2>&1 || echo "ev $1 $t FAILED"
  $PY chain.py $1 $t $2 $n > ana/${t}_$1_chain.txt 2>&1 || echo "chain $1 $t FAILED"; $PY ww.py $1 $t $2 $PWD/bin/blink_w4 > ana/${t}_$1_ww.txt 2>&1 || echo "ww $1 $t FAILED"; done; done
$PY exactcmp.py $T && [ ${T#e} != $T ] && ( flock 9; echo "8000 2 exactcpd_$T exactcpd.sh $T 2" >> todo.txt ) 9> .tend.lock   # the CPD step is a job of its own
echo EXACT_DONE
