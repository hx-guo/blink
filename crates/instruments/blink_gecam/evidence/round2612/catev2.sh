#!/bin/bash
# exactcpd result <in> again with the event files of the version rule in the GRB step, as <tag>1; then the material of catev.sh. usage: catev2.sh <in, e.g. e12> <tag, e.g. e4> <processes>
cd /scratchfs2/gecam/guohx/round2612/gecam; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 EV_PROCS=$3 EV_FROM="$1"; PY=/scratchfs2/gecam/guohx/venv/bin/python; T=${2}1
for x in "a 2" "b 8" "c 4"; do set -- $x "$1" "$2" "$3"; s=$1; m=$2; I=$3; n=$(wc -l < ana/${I%?}_days_$s.txt)
  for i in $(seq 0 $((m-1))); do for k in rows.csv.gz ledger.csv; do ln -sf ${I}_${s}_${i}_$k ana/${T}_${s}_${i}_$k; done; done
  $PY chain.py $s $T $m $n > ana/${T}_${s}_chain.txt 2>&1 || echo "chain $s FAILED"; $PY ev.py $s $T 0 1 > ana/${T}_${s}_ev.log 2>&1 || echo "ev $s FAILED"
  $PY chain.py $s $T $m $n > ana/${T}_${s}_chain.txt 2>&1 || echo "chain $s FAILED"; $PY ww.py $s $T $m $PWD/bin/blink_w4 > ana/${T}_${s}_ww.txt 2>&1 || echo "ww $s FAILED"
  $PY - $s $I $T <<'P'
import csv, gzip, sys
s, a, b = sys.argv[1:]; A, B = ({r["start"]: r for r in csv.DictReader(gzip.open("ana/%s_%s_catalog.csv.gz" % (t, s), "rt"))} for t in (a, b))
print("FILES", s, len(A), "->", len(B), "gone", [(k[:23], A[k]["tgf"][:10]) for k in A if k not in B], "back", [(k[:23], B[k]["tgf"][:10]) for k in B if k not in A], "marks", [(k[:19], A[k]["undecided"], "->", B[k]["undecided"]) for k in A if k in B and A[k]["undecided"] != B[k]["undecided"]], flush=True)
P
  shift 2; done
./catev.sh $2 $3
