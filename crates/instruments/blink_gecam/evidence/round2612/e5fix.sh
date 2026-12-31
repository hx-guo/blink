#!/bin/bash
# exact_e5: bundle_r0.tar grew by gecam-a 2025-05-24 between its first two steps, so that day has candidates without a value. Do the day, then GECAM-A again.
cd /scratchfs2/gecam/guohx/round2612/gecam; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; PY=/scratchfs2/gecam/guohx/venv/bin/python; T=e5; export BUNDLES=ana/${T}_bundles.txt EV_PROCS=2 EV_FROM="e10 e11 e30 e31 e41"
for i in $(seq 200); do grep -q "SIDE_DONE\|FAILED" logs/exact_e5.out && break; sleep 180; done; grep -q SIDE_DONE logs/exact_e5.out || { echo "e5 not done"; exit 1; }
echo 20250524 > ana/fix_day.txt; grep -qx "2025-05-24\|20250524" ana/e5_days_a.txt || echo "day not in the list"
LIST=ana/fix_l.csv.gz $PY sel.py a x 0 1 ana/fix_day.txt; zcat ana/fix_l.csv.gz > ana/fix_l.csv; $PY exactlive.py ana/fix_l.csv ana/exact.csv 2
EXACT=ana/exact.csv LIST=ana/fix_l.csv.gz $PY sel.py a x 0 1 ana/fix_day.txt; zcat ana/fix_l.csv.gz > ana/fix_l2.csv; $PY exactside.py ana/fix_l2.csv ana/exact.csv ana/fix_x.csv 2 || exit 1
$PY - <<'Q'
import csv
D=("gecam-a","2025-05-24"); new=[r for r in csv.DictReader(open("ana/fix_x.csv")) if (r["inst"],r["start"][:10])==D]
for f,gap in (("ana/e5_exact2.csv",0),("ana/e5_exact2gap.csv",1)):
    R=csv.DictReader(open(f)); H=R.fieldnames; old=[r for r in R if (r["inst"],r["start"][:10])!=D]; w=csv.DictWriter(open(f,"w"),H); w.writeheader(); w.writerows(old)
    for r in new: w.writerow({**r,"factor":"1"} if gap and r["factor_first"] and float(r["factor_first"])==1 else r)
print("rows of the day",len(new))
Q
n=$(wc -l < ana/${T}_days_a.txt)
for t in ${T}0 ${T}1; do X=ana/e5_exact2.csv; [ $t = ${T}0 ] && X=ana/e5_exact2gap.csv; for i in 0 1; do EXACT=$X $PY sel.py a ana/${t}_a_$i $i 2 ana/${T}_days_a.txt; done; rm -f ana/${t}_a_ev_?.csv.gz
  $PY chain.py a $t 2 $n > ana/${t}_a_chain.txt 2>&1 || echo "chain FAILED"; $PY ev.py a $t 0 1 > ana/${t}_a_ev.log 2>&1 || echo "ev FAILED"; $PY chain.py a $t 2 $n > ana/${t}_a_chain.txt 2>&1 || echo "chain FAILED"; $PY ww.py a $t 2 $PWD/bin/blink_w4 > ana/${t}_a_ww.txt 2>&1 || echo "ww FAILED"; done
$PY exactcmp.py $T ana/e5_exact2.csv; echo FIX_DONE
