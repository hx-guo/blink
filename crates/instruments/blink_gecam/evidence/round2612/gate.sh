#!/bin/bash
# Detached on lxlogin: tend.sh every 10 min until val9c.sh is done, then gate.py once and tend.sh until the queue file is empty. At most 14 h.
cd /scratchfs2/gecam/guohx/round2612/gecam; exec >> logs/gate.out 2>&1
for i in $(seq 84); do
  ./tend.sh; sleep 120
  if grep -q DONE logs/val9c.out 2>/dev/null; then [ -e gate_done ] || { date; ./py.sh gate.py; touch gate_done; ./tend.sh; sleep 120; }; [ -s todo.txt ] || { date; echo GATE_END; exit; }; fi
  sleep 480
done; echo GATE_TIMEOUT
