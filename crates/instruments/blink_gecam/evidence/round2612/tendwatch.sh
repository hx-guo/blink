#!/bin/bash
# Detached on lxlogin: rerun_left.py and tend.sh every 10 min, at most 72 h; ends when the backlog is complete and nothing is queued by todo.txt.
cd /scratchfs2/gecam/guohx/round2612/gecam; exec >> logs/tendwatch.out 2>&1; echo "start $(hostname) $(date +%FT%T)"
for i in $(seq 432); do
  ( flock 9; ./py.sh rerun_left.py | grep -v PY_EXIT ) 9> .tend.lock
  ./tend.sh; sleep 120; grep -q "ALL DONE" tend.log && [ ! -s todo.txt ] && ! /afs/ihep.ac.cn/soft/common/sysgroup/hep_job/bin/hep_q -u guohx | grep -q rerun_hours.sh && { echo "end $(date +%FT%T)"; exit; }
  sleep 480
done
