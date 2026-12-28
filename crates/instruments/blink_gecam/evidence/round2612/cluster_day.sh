#!/bin/bash
# usage: cluster_day.sh <bin> <tasks "inst day" lines file> <shard> <shards>
# Search each day on the cluster stream; keep the reduced pool in ana/cl/<inst>_<day>.tar
R=/scratchfs2/gecam/guohx/round2612/gecam; PY=/scratchfs2/gecam/guohx/venv/bin/python; export PYTHONDONTWRITEBYTECODE=1 GECAM_CLUSTER_SEARCH=1
L=$(mktemp -d ${_CONDOR_SCRATCH_DIR:-/tmp}/gc.XXXX); trap 'rm -rf $L' EXIT; mkdir -p $R/ana/cl; i=0
while read -r I D; do
  k=$i; i=$((i+1)); [ $((k % $4)) -eq $3 ] || continue
  d=${D//-/}; cd $L; rm -rf data out; mkdir out
  /usr/bin/time -f "$I $D %e s %M kB" $1 search $D $D --instrument $I 2>&1 >/dev/null | tail -1
  P=$(ls -d data/*/)${D:0:4}/${D:5:2}/$d
  $PY $R/reduce_day.py ${P}_signals.json out/${d}_pool.csv.gz out/${d}_vec.jsonl.gz && cp ${P}_hours.json out/ && tar cf $R/ana/cl/${I}_$d.tar -C out .
done < $2
echo CL_DONE
