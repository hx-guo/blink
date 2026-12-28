#!/bin/bash
# usage: final.sh sel   queue the selection shards (after tend.py says ALL DONE)
#        final.sh sum   queue chain + catalogue + lightning (after all 14 shards have ended)
cd /scratchfs2/gecam/guohx/round2612/gecam
case $1 in
sel) for x in "a 2" "b 8" "c 4"; do set -- $x; for i in $(seq 0 $(($2-1))); do echo "8000 1 sel_s2_$1_$i sel.sh $1 s2 $i $2"; done; done >> todo.txt;;
sum) n=$(grep -l "PY_EXIT=0" logs/sel_s2_*.out | wc -l); [ $n = 14 ] || { echo "only $n of 14 shards ended well"; exit 1; }
     echo "8000 1 sum_s2 sum.sh s2 507 2080 880" >> todo.txt;;
esac
./subm.sh todo.txt
