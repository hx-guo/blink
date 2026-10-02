#!/bin/bash
# Pull-based day worker for a GECAM run.
# usage: worker.sh <run_dir> <task_list> <worker_tag>
#   run_dir   contains blink (binary, md5 recorded in PROVENANCE) and reduce_day.py
#   task_list lines "<instrument> <YYYY-MM-DD>", e.g. "gecam-c 2023-06-15"
# Per day: search into node-local scratch, reduce into run_dir, copy the hour
# ledger last (its presence marks the day done). A failed day leaves a .failed
# marker and its lock, so it is visible and is not silently retried.
set -u
RUN=$1; TASKS=$2; TAG=$3
PY=/scratchfs2/gecam/guohx/venv/bin/python
LOCAL=${_CONDOR_SCRATCH_DIR:-/tmp}/gecam_$TAG.$$
mkdir -p $LOCAL $RUN/locks $RUN/status
echo "worker $TAG host $(hostname) start $(date +%FT%T)"
while read -r INST DAY; do
  [ -z "$INST" ] && continue
  KEY=${INST}_${DAY}
  D=${DAY//-/}; Y=${DAY:0:4}; M=${DAY:5:2}
  OUT=$RUN/$INST/$Y
  [ -e $OUT/${D}_hours.json ] && continue
  mkdir $RUN/locks/$KEY 2>/dev/null || continue
  mkdir -p $OUT
  T0=$(date +%s)
  cd $LOCAL && rm -rf data
  /usr/bin/time -f "%e s %M kB" -o $LOCAL/time.txt $RUN/blink search $DAY $DAY --instrument $INST > /dev/null 2> $LOCAL/search.err
  RC=$?
  NAME=$(ls -d data/*/ 2>/dev/null | head -1)
  SIG=${NAME}${Y}/${M}/${D}_signals.json
  HRS=${NAME}${Y}/${M}/${D}_hours.json
  if [ $RC -ne 0 ] || [ ! -e "$HRS" ] || [ ! -e "$SIG" ]; then
    { echo "search rc=$RC"; tail -n 20 $LOCAL/search.err; } > $RUN/status/$KEY.failed
    continue
  fi
  if ! $PY $RUN/reduce_day.py $SIG $OUT/${D}_pool.csv.gz $OUT/${D}_vec.jsonl.gz > $LOCAL/reduce.out 2>&1; then
    { echo "reduce failed"; tail -n 20 $LOCAL/reduce.out; } > $RUN/status/$KEY.failed
    continue
  fi
  ERR=${NAME}${Y}/${M}/${D}_errors.txt
  [ -e "$ERR" ] && cp $ERR $OUT/${D}_errors.txt
  cp $HRS $OUT/.${D}_hours.json.tmp && mv -f $OUT/.${D}_hours.json.tmp $OUT/${D}_hours.json
  echo "$KEY $(cat $LOCAL/time.txt) total $(( $(date +%s) - T0 )) s $(cat $LOCAL/reduce.out) host $(hostname)" >> $RUN/status/done_$TAG.log
  rm -rf data
done < $TASKS
rm -rf $LOCAL
echo "worker $TAG end $(date +%FT%T)"
