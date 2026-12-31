#!/bin/bash
# usage: catev.sh <tag> <processes>: material around all catalogue events in forselection/, then the two-sided statistics
cd /scratchfs2/gecam/guohx/round2612/gecam; ./py.sh catev.py $1 forselection $2 && ./py.sh sidestat.py forselection; echo CATEV_DONE
