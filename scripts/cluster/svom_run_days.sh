#!/bin/bash
# job_run.sh <worker> <nworkers> <days file> <out tag>: search (+exposure) and vet each day in
# node-local space; append the day's four files to one tar per worker. Days already in any tar are skipped.
B=/scratchfs2/gecam/guohx/round2612/svom
W=$(mktemp -d ${TMPDIR:-/tmp}/svomrun.XXXXXX); trap 'rm -rf $W' EXIT
cd $W; cp $B/blink_search $B/blink_vet .; mkdir -p $B/out_$4
O=$B/out_$4/w$1.tar; L=$B/logs/run_$4_$1.log
cat $B/out_$4/*.done 2>/dev/null > done.txt
echo "$(hostname) $(date) $(md5sum blink_search blink_vet | cut -c1-12 | tr '\n' ' ')" >> $L
n=0
while read -r d; do
  k=$((n % $2)); n=$((n + 1))
  [ $k -eq $1 ] || continue
  grep -q "^$d" done.txt && continue
  t0=$(date +%s)
  /usr/bin/time -f "%MkB" ./blink_search search $d $d --instrument svom-grm > s.log 2>&1 || { echo "$d SEARCH_FAIL $(tail -2 s.log)" >> $L; continue; }
  t1=$(date +%s)
  p=data/SVOM_GRM/${d:0:4}/${d:5:2}/${d//-/}
  ./blink_vet vet $d $d --instrument svom-grm --max-fa 20 > v.log 2>&1 || { echo "$d VET_FAIL $(tail -2 v.log)" >> $L; continue; }
  # a day with no searched hour gets no exposure file
  if ls ${p}_signals.json ${p}_hours.json ${p}_vet.json > /dev/null && { [ -f ${p}_exposure.json ] || ! grep -q '"status":"searched"' <(tr -d ' \n' < ${p}_hours.json); }; then
    tar rf $O data && echo "$d" >> $B/out_$4/w$1.done
    echo "$d search $((t1 - t0))s vet $(($(date +%s) - t1))s $(tail -1 s.log) | $(tail -1 v.log)" >> $L
  else echo "$d MISSING_OUTPUT" >> $L; fi
  rm -rf data
done < $B/$3
echo "WORKER_DONE $(date)" >> $L
