#!/bin/bash
# Static-shard day worker, one output file per job. usage: worker2.sh <binary> <task_list> <shard> <shards> <tag>
# Output run_w1/<instrument>/bundle_<tag>.tar with members <day>/<file>; use a new tag for every submission.
# Make the list with status.py (remaining_*.txt) when no other worker is running on it.
BIN=$1; TASKS=$2; TAG=$5; R=/scratchfs2/gecam/guohx/round2612/gecam; PY=/scratchfs2/gecam/guohx/venv/bin/python; export PYTHONDONTWRITEBYTECODE=1
L=$(mktemp -d ${_CONDOR_SCRATCH_DIR:-/tmp}/gw.XXXX); trap 'rm -rf $L' EXIT
END=$(( $(date +%s) + 19*3600 )); awk -v i=$3 -v n=$4 'NR%n==i' $TASKS > $L/list
echo "worker2 $TAG $(hostname) $(date +%FT%T) days $(wc -l < $L/list)"
while read -r INST DAY; do
  [ $(date +%s) -gt $END ] && break
  D=${DAY//-/}; cd $L; rm -rf data $D; mkdir -p $D b/$INST $R/run_w1/$INST
  /usr/bin/time -f "%e s %U cpu-s %M kB" -o $D/time.txt $BIN search $DAY $DAY --instrument $INST >/dev/null 2>search.err; RC=$?
  P=$(ls -d data/*/ 2>/dev/null | head -1)${DAY:0:4}/${DAY:5:2}/$D
  if [ $RC -ne 0 ] || [ ! -e ${P}_hours.json ] || ! $PY $R/reduce_day.py ${P}_signals.json $D/${D}_pool.csv.gz $D/${D}_vec.jsonl.gz > $D/reduce.txt 2>&1; then
    echo "$INST $DAY FAILED rc=$RC $(tail -n 2 search.err | tr '\n' ' ')"; continue; fi
  cp ${P}_hours.json $D/; cp ${P}_exposure.json ${P}_errors.txt $D/ 2>/dev/null
  tar rf b/$INST/b.tar $D && cp b/$INST/b.tar $R/run_w1/$INST/bundle_$TAG.tmp && mv -f $R/run_w1/$INST/bundle_$TAG.tmp $R/run_w1/$INST/bundle_$TAG.tar
  echo "$INST $DAY $(cat $D/time.txt) $(cat $D/reduce.txt)"
done < $L/list
echo "worker2 $TAG end $(date +%FT%T)"
