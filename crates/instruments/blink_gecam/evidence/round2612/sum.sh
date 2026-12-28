#!/bin/bash
# After all sel.sh shards: chain, catalogue and lightning. usage: sum.sh <tag> <days a> <days b> <days c>
R=/scratchfs2/gecam/guohx/round2612/gecam; cd $R; T=$1; export PYTHONDONTWRITEBYTECODE=1 PY=/scratchfs2/gecam/guohx/venv/bin/python
for x in "a 2 $2" "b 8 $3" "c 4 $4"; do set -- $x
  [ $T = s2 ] && rm -f ana/${T}_$1_ev_?.csv.gz
  $PY chain.py $1 $T $2 $3 > ana/${T}_$1_chain.txt 2>&1 || { echo "chain $1 FAILED"; tail -2 ana/${T}_$1_chain.txt; continue; }
  $PY ev.py $1 $T 0 1 > ana/${T}_$1_ev.log 2>&1 || echo "ev $1 FAILED"
  $PY chain.py $1 $T $2 $3 > ana/${T}_$1_chain.txt 2>&1 || echo "chain $1 FAILED"   # again, now with the GRB rule
  tail -10 ana/${T}_$1_chain.txt; $PY ww.py $1 $T $2 $R/bin/blink_w4 > ana/${T}_$1_ww.txt 2>&1 || echo "ww $1 FAILED"; done; echo SUM_DONE
