#!/bin/bash
# exact background live time and the two sides for every candidate, then the whole chain. usage: sideall.sh <tag> <processes> [tag whose days and bundles are taken]
# <tag>0 = two sides only next to a gap (the state before), <tag>1 = the final rules. Candidates already in ana/exact.csv are not read again for the live time.
cd /scratchfs2/gecam/guohx/round2612/gecam; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; PY=/scratchfs2/gecam/guohx/venv/bin/python; T=$1; P=$2; X=ana/${T}_exact2.csv; X0=ana/${T}_exact2gap.csv
if [ -n "$3" ]; then for k in days_a.txt days_b.txt days_c.txt bundles.txt; do cp ana/$3_$k ana/${T}_$k; done; fi
[ -s ana/${T}_days_c.txt ] || $PY exactdays.py $T || exit 1
if [ ! -d snap/$T ]; then for d in run_patch run_rerun; do mkdir -p snap/$T/$d; ln $d/bundle_*.tar snap/$T/$d/; done; fi; export SNAP=snap/$T   # the same content for every step; remove snap/<tag> afterwards
sh="a:0:2 a:1:2 b:0:8 b:1:8 b:2:8 b:3:8 b:4:8 b:5:8 b:6:8 b:7:8 c:0:4 c:1:4 c:2:4 c:3:4"; export PY T X X0 BUNDLES=ana/${T}_bundles.txt EV_PROCS=$P EV_FROM="e10 e11 e30 e31 e41 e50 e51"
par() { echo $sh | tr ' ' '\n' | xargs -P $P -I{} bash -c "IFS=: read s i n <<< {}; $1" || { echo "$2 FAILED"; exit 1; }; }
par 'LIST=ana/${T}_list_${s}_$i.csv.gz $PY sel.py $s x $i $n ana/${T}_days_$s.txt' LIST
for f in ana/${T}_list_?_?.csv.gz; do zcat $f; done | awk 'NR==1 || !/^inst,/' > ana/${T}_list.csv; date
$PY exactlive.py ana/${T}_list.csv ana/exact.csv $P || { echo EXACT FAILED; exit 1; }; date
par 'EXACT=ana/exact.csv LIST=ana/${T}_list2_${s}_$i.csv.gz $PY sel.py $s x $i $n ana/${T}_days_$s.txt' LIST2
for f in ana/${T}_list2_?_?.csv.gz; do zcat $f; done | awk 'NR==1 || !/^inst,/' > ana/${T}_list2.csv; rm -f ana/${T}_list2_?_?.csv.gz ana/${T}_list_?_?.csv.gz; date
SIDE_FROM=$([ -s ana/e5_exact2.csv ] && [ $T != e5 ] && echo ana/e5_exact2.csv) $PY exactside.py ana/${T}_list2.csv ana/exact.csv $X $P || echo "SIDE had errors, values of those candidates not changed"; date
$PY - $X $X0 <<'Q'
import csv, sys
r = csv.DictReader(open(sys.argv[1])); w = csv.DictWriter(open(sys.argv[2], "w"), r.fieldnames); w.writeheader()
for x in r:
    if x["factor_first"] and float(x["factor_first"]) == 1: x["factor"] = "1"
    w.writerow(x)
Q
par 'EXACT=$X0 $PY sel.py $s ana/${T}0_${s}_$i $i $n ana/${T}_days_$s.txt; EXACT=$X $PY sel.py $s ana/${T}1_${s}_$i $i $n ana/${T}_days_$s.txt' SEL
for t in ${T}0 ${T}1; do for x in "a 2" "b 8" "c 4"; do set -- $x; n=$(wc -l < ana/${T}_days_$1.txt); rm -f ana/${t}_$1_ev_?.csv.gz
  $PY chain.py $1 $t $2 $n > ana/${t}_$1_chain.txt 2>&1 || echo "chain $1 $t FAILED"; $PY ev.py $1 $t 0 1 > ana/${t}_$1_ev.log 2>&1 || echo "ev $1 $t FAILED"
  $PY chain.py $1 $t $2 $n > ana/${t}_$1_chain.txt 2>&1 || echo "chain $1 $t FAILED"; $PY ww.py $1 $t $2 $PWD/bin/blink_w4 > ana/${t}_$1_ww.txt 2>&1 || echo "ww $1 $t FAILED"; done; done
$PY exactcmp.py $T $X; echo SIDE_DONE
