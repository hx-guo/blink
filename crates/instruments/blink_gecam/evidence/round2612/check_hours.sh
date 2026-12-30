#!/bin/bash
# Search only the listed hours of each day through a symlink tree. usage: rerun_hours.sh <bin> <list "inst day hh,hh,..."> <shard> <shards> <tag>
# Random check of hours that are NOT searched again. Output run_check/bundle_<tag>.tar, members <inst>/<day>/<file>; hours.json lists the other hours as missing, the reader takes only listed hours.
BIN=$1; TAG=$5; R=/scratchfs2/gecam/guohx/round2612/gecam; PY=/scratchfs2/gecam/guohx/venv/bin/python; export PYTHONDONTWRITEBYTECODE=1
L=$(mktemp -d ${_CONDOR_SCRATCH_DIR:-/tmp}/gp.XXXX); trap 'rm -rf $L' EXIT; mkdir -p $R/run_check $L/b; END=$(( $(date +%s) + 20*3600 ))
awk -v i=$3 -v n=$4 'NR%n==i' $2 > $L/list; echo "patch $TAG $(hostname) $(date +%FT%T) days $(wc -l < $L/list)"
while read -r I DAY HH; do
  [ $(date +%s) -gt $END ] && { echo STOPPED_AT $I $DAY; break; }
  D=${DAY//-/}; d6=${D:2}; Y=${DAY:0:4}; M=${DAY:5:2}; dd=${DAY:8:2}; rm -rf $L/arc $L/data
  case $I in
    gecam-c) A=/gecamfs/hebs/Archived-DATA/GSDC/LEVEL1/daily/$Y/$M/$dd; T=$L/arc/$Y/$M/$dd;;
    gecam-a) A=/gecamfs/Archived-DATA/GSDC/LEVEL1/daily/$Y/$M/$dd/GECAM_A; T=$L/arc/$Y/$M/$dd/GECAM_A;;
    gecam-b) A=/gecamfs/Archived-DATA/GSDC/LEVEL1/daily/$Y/$M/$dd/GECAM_B; T=$L/arc/$Y/$M/$dd/GECAM_B;;
  esac
  for s in GRD_evt CPD_evt posatt GRD_EVT CPD_EVT POSATT; do [ -d $A/$s ] || continue; mkdir -p $T/$s
    for h in ${HH//,/ }; do for f in $A/$s/*_${d6}_${h}*_v*.fits; do [ -e $f ] && ln -s $f $T/$s/; done; done; done
  export GECAM_ARCHIVE=$L/arc GECAM_C_ARCHIVE=$L/arc; cd $L; O=$L/b/$I/$D; mkdir -p $O
  /usr/bin/time -f "%e s %U cpu-s %M kB" -o $O/time.txt $BIN search $DAY $DAY --instrument $I >/dev/null 2>search.err; RC=$?
  P=$(ls -d data/*/ 2>/dev/null | head -1)$Y/$M/$D
  if [ $RC -ne 0 ] || ! $PY $R/reduce_day.py ${P}_signals.json $O/${D}_pool.csv.gz $O/${D}_vec.jsonl.gz > $O/reduce.txt 2>&1; then echo "$I $DAY FAILED rc=$RC $(tail -n 2 search.err | tr '\n' ' ')"; rm -rf $O; continue; fi
  cp ${P}_hours.json $O/; cp ${P}_exposure.json $O/ 2>/dev/null; echo "$HH" > $O/hours.txt; basename $BIN > $O/bin.txt
  echo "$I $DAY $HH $(cat $O/time.txt) $(cat $O/reduce.txt)"
  tar cf $R/run_check/bundle_$TAG.tmp -C $L/b . && mv -f $R/run_check/bundle_$TAG.tmp $R/run_check/bundle_$TAG.tar
done < $L/list
echo "patch $TAG end"
