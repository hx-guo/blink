#!/bin/bash
# The final chain with the frozen rules: exact live time and two sides (<tag>1), then S4 with the exact CPD live time (<tag>2) and its lightning match.
# usage: final.sh <tag> <processes>, log logs/exact_<tag>.out. The statistics are made afterwards, and only if the second audit finds no wrong file.
cd /scratchfs2/gecam/guohx/round2612/gecam; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; PY=/scratchfs2/gecam/guohx/venv/bin/python; T=$1
rm -f ana/${T}_days_?.txt; ./sideall.sh $T $2; tail -n 0 /dev/null
$PY exactcpd.py ${T}1 ${T}2 $2 || { echo CPD FAILED; exit 1; }; export EV_PROCS=$2 EV_FROM="e50 e51 ${T}0 ${T}1"
for x in "a 2" "b 8" "c 4"; do set -- $x; n=$(wc -l < ana/${T}_days_$1.txt); rm -f ana/${T}2_$1_ev_?.csv.gz
  $PY chain.py $1 ${T}2 $2 $n > ana/${T}2_$1_chain.txt 2>&1 || echo "chain $1 FAILED"; $PY ev.py $1 ${T}2 0 1 > ana/${T}2_$1_ev.log 2>&1 || echo "ev $1 FAILED"
  $PY chain.py $1 ${T}2 $2 $n > ana/${T}2_$1_chain.txt 2>&1 || echo "chain $1 FAILED"; $PY ww.py $1 ${T}2 $2 $PWD/bin/blink_w4 > ana/${T}2_$1_ww.txt 2>&1 || echo "ww $1 FAILED"; done
$PY exactcpdcmp.py ${T}1 ${T}2; echo FINAL_DONE
