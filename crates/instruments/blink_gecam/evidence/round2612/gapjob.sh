#!/bin/bash
# gap scan of the run_v4 hours in use, candidates next to a gap, rerun lists. usage: gapjob.sh <processes>
cd /scratchfs2/gecam/guohx/round2612/gecam
./py.sh gapscan.py gap_v4.txt ana/gap_v4.csv $1 | grep -q "^END" && ./py.sh candgap.py ana/gap_v4.csv ana/candgap.csv 4 && ./py.sh mkgaprerun.py ana/gap_v4.csv ana/candgap.csv; echo GAPJOB_DONE
