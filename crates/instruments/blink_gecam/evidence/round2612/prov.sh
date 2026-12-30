#!/bin/bash
# Provisional chain over the days of this round finished so far (no GRB rule), then the pile check of old and new catalogues.
R=/scratchfs2/gecam/guohx/round2612/gecam; cd $R; T=p1
for x in "a 1" "b 3" "c 2"; do set -- $x; cp run_w1/gecam-$1/merged.txt ana/p1_days_$1.txt; for i in $(seq 0 $(($2-1))); do echo "$1 ana/p1_$1_$i $i $2 ana/p1_days_$1.txt"; done; done | xargs -P 3 -L 1 ./py.sh -B sel.py
for x in "a 1" "b 3" "c 2"; do set -- $x; ./py.sh -B chain.py $1 p1 $2 $(sort -u ana/p1_days_$1.txt | wc -l) | tee ana/p1_$1_chain.txt | tail -4; done
./py.sh pilecand.py s1 p1; echo PROV_DONE
