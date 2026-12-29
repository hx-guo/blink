#!/bin/bash
# Pull-based day worker that skips bundled days (tend.py starts it). usage: worker3.sh <binary> <task_list> <tag>
# task_list lines: "<instrument> <YYYY-MM-DD> ...". One output file per day,
# run_w1/<instrument>/<YYYYMMDD>.tar (pool, vec, hours, exposure, errors, timing).
# The .part file is the lock: a day whose .part stays behind was interrupted or
# failed (its content says which) and is not retried silently.
BIN=$1; TASKS=$2; TAG=$3
R=/scratchfs2/gecam/guohx/round2612/gecam; RUN=$R/run_w1
PY=/scratchfs2/gecam/guohx/venv/bin/python; export PYTHONDONTWRITEBYTECODE=1
L=$(mktemp -d ${_CONDOR_SCRATCH_DIR:-/tmp}/gw.XXXX); trap 'rm -rf $L' EXIT
END=$(( $(date +%s) + 20*3600 ))   # no new day in the last 4 h of the 24 h limit
echo "worker $TAG $(hostname) start $(date +%FT%T)"
while read -r INST DAY REST; do
  [ $(date +%s) -gt $END ] && break
  [ $INST = gecam-a ] && [ $(date +%s) -gt $((END - 13*3600)) ] && continue   # a day can take 16 h: only in the first 7 h
  D=${DAY//-/}; Y=${DAY:0:4}; M=${DAY:5:2}; O=$RUN/$INST; mkdir -p $O
  [ -e $O/$D.tar ] && continue
  grep -qx $D $O/merged.txt 2>/dev/null && continue   # already in a bundle
  ( set -C; echo "running $TAG $(hostname) $(date +%FT%T)" > $O/$D.part ) 2>/dev/null || continue
  T0=$(date +%s); cd $L && rm -rf data out && mkdir out
  /usr/bin/time -f "%e s %U cpu-s %M kB" -o out/time.txt $BIN search $DAY $DAY --instrument $INST >/dev/null 2>search.err
  RC=$?
  P=$(ls -d data/*/ 2>/dev/null | head -1)$Y/$M/$D
  if [ $RC -ne 0 ] || [ ! -e ${P}_hours.json ] || [ ! -e ${P}_signals.json ]; then
    { echo "FAILED search rc=$RC $TAG $(hostname)"; tail -n 5 search.err; } > $O/$D.part; echo "$INST $DAY FAILED rc=$RC"; continue
  fi
  if ! $PY $R/reduce_day.py ${P}_signals.json out/${D}_pool.csv.gz out/${D}_vec.jsonl.gz > out/reduce.txt 2>&1; then
    { echo "FAILED reduce $TAG"; tail -n 5 out/reduce.txt; } > $O/$D.part; echo "$INST $DAY FAILED reduce"; continue
  fi
  basename $BIN > out/bin.txt; cp ${P}_hours.json out/; [ -e ${P}_exposure.json ] && cp ${P}_exposure.json out/; [ -e ${P}_errors.txt ] && cp ${P}_errors.txt out/
  tar cf $O/.$D.tmp -C out . && mv -f $O/.$D.tmp $O/$D.part && mv -f $O/$D.part $O/$D.tar
  echo "$INST $DAY $(cat out/time.txt) total $(( $(date +%s)-T0 )) s $(cat out/reduce.txt)"
done < $TASKS
echo "worker $TAG end $(date +%FT%T)"
