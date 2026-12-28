#!/bin/bash
# After all sel.sh shards: chain, catalogue and lightning. usage: sum.sh <tag> <days a> <days b> <days c>
R=/scratchfs2/gecam/guohx/round2612/gecam; cd $R; T=$1; export PYTHONDONTWRITEBYTECODE=1 PY=/scratchfs2/gecam/guohx/venv/bin/python
for x in "a 2 $2" "b 8 $3" "c 4 $4"; do set -- $x
  $PY chain.py $1 $T $2 $3 > ana/${T}_$1_chain.txt 2>&1 || { echo "chain $1 FAILED"; tail -2 ana/${T}_$1_chain.txt; continue; }
  tail -6 ana/${T}_$1_chain.txt; $PY ww.py $1 $T $2 $R/bin/blink_w4 > ana/${T}_$1_ww.txt 2>&1 || echo "ww $1 FAILED"; done; echo SUM_DONE
