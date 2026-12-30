#!/bin/bash
# pile check of the old (s1) and provisional new (p1) catalogues, one process per satellite is not needed: two tags side by side
cd /scratchfs2/gecam/guohx/round2612/gecam; for t in "$@"; do ./py.sh pilecand.py $t & done; wait; echo CAND_DONE
