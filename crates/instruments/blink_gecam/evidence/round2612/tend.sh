#!/bin/bash
# tend.py detached from the ssh session, one at a time; the output goes to tend.log. usage: tend.sh ; sleep 120 ; cat tend.log
cd /scratchfs2/gecam/guohx/round2612/gecam
nohup flock -n .tend.lock ./py.sh tend.py "$@" > tend.log 2>&1 < /dev/null &
