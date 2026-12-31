#!/bin/bash
# Detached. When ready.py finds nothing missing: the second audit and the final chain, once. Log logs/finalwait.out
cd /scratchfs2/gecam/guohx/round2612/gecam; P=/scratchfs2/gecam/guohx/venv/bin/python; export PYTHONDONTWRITEBYTECODE=1
for i in $(seq 288); do
  if $P ready.py > ready.txt 2>&1; then
    sleep 60; ./tend.sh; sleep 60; $P ready.py || exit 1   # the last days are bundled now
    (flock 9; { echo "16000 8 audit2 py.sh auditfiles.py ana/audit2.csv 8"; echo "40000 8 exact_e9 final.sh e9 8"; cat todo.txt; } > todo.new && mv todo.new todo.txt) 9>.todo.lock; echo "QUEUED $(date)"; exit 0
  fi
  sleep 600
done; echo "gave up"; tail -n 5 ready.txt
