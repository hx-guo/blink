#!/bin/bash
# S4 with the exact CPD live time, after exact.sh. usage: exactcpd.sh <tag of exact.sh> <processes>; compares <tag>1 with <tag>2
cd /scratchfs2/gecam/guohx/round2612/gecam; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; PY=/scratchfs2/gecam/guohx/venv/bin/python; T=$1
grep -q CMP_END logs/exact_$T.out || { echo "exact.sh $T has not ended"; exit 1; }
$PY exactcpd.py ${T}1 ${T}2 $2 || { echo CPD FAILED; exit 1; }
for x in "a 2" "b 8" "c 4"; do set -- $x; n=$(wc -l < ana/${T}_days_$1.txt); rm -f ana/${T}2_$1_ev_?.csv.gz
  $PY chain.py $1 ${T}2 $2 $n > ana/${T}2_$1_chain.txt 2>&1 || echo "chain $1 FAILED"; $PY ev.py $1 ${T}2 0 1 > ana/${T}2_$1_ev.log 2>&1 || echo "ev $1 FAILED"
  $PY chain.py $1 ${T}2 $2 $n > ana/${T}2_$1_chain.txt 2>&1 || echo "chain $1 FAILED"; done
$PY exactcpdcmp.py ${T}1 ${T}2; echo CPD_DONE
