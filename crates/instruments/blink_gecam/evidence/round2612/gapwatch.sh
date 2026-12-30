#!/bin/bash
# Detached on lxlogin: tend.sh every 10 min; when gapjob.sh has written todo_add.txt it goes to the front of todo.txt once. At most 20 h.
cd /scratchfs2/gecam/guohx/round2612/gecam; exec >> logs/gapwatch.out 2>&1
for i in $(seq 120); do
  if [ -s todo_add.txt ] && [ ! -e todo_add.done ]; then ( flock 9; cat todo_add.txt todo.txt > todo.new && mv todo.new todo.txt; ) 9> .tend.lock; touch todo_add.done; date; echo QUEUED; fi
  ./tend.sh; sleep 90
  [ -e todo_add.done ] && [ ! -s todo.txt ] && { date; echo WATCH_END; exit; }
  sleep 510
done; echo WATCH_TIMEOUT
