#!/bin/bash
# Search days without the hours that can never finish (events piled up on single time stamps, see pile.py).
# usage: skipday.sh <binary> <list "inst YYYY-MM-DD hh,hh"> <tag>. The day must be held by a FAILED .part file.
# Same output as worker3.sh plus skipped_hours.txt; hours.json lists the skipped hours as missing, so they carry no live time.
BIN=$1; LIST=$2; TAG=$3; R=/scratchfs2/gecam/guohx/round2612/gecam; PY=/scratchfs2/gecam/guohx/venv/bin/python; export PYTHONDONTWRITEBYTECODE=1
L=$(mktemp -d ${_CONDOR_SCRATCH_DIR:-/tmp}/gk.XXXX); trap 'rm -rf $L' EXIT; echo "skipday $TAG $(hostname) start $(date +%FT%T)"
while read -r I DAY HH; do
  D=${DAY//-/}; Y=${DAY:0:4}; M=${DAY:5:2}; dd=${DAY:8:2}; O=$R/run_w1/$I
  grep -q "^FAILED never finishes" $O/$D.part 2>/dev/null || { echo "$I $DAY not held, left alone"; continue; }
  echo "running $TAG $(hostname) $(date +%FT%T)" > $O/$D.part
  case $I in
    gecam-c) S=$Y/$M/$dd; A=/gecamfs/hebs/Archived-DATA/GSDC/LEVEL1/daily/$S;;
    gecam-a) S=$Y/$M/$dd/GECAM_A; A=/gecamfs/Archived-DATA/GSDC/LEVEL1/daily/$S;;
    gecam-b) S=$Y/$M/$dd/GECAM_B; A=/gecamfs/Archived-DATA/GSDC/LEVEL1/daily/$S;;
  esac
  cd $L; rm -rf arc data out; mkdir -p arc/$S out; n=0
  for s in $A/*/; do s=$(basename $s); mkdir arc/$S/$s; for f in $A/$s/*; do
    h=$(basename $f | sed -nE 's/.*_[0-9]{6}_([0-9]{2}).*/\1/p')
    case $s,",$HH," in GRD_[eE]*,*",$h,"*) n=$((n+1)); continue;; esac
    ln -s $f arc/$S/$s/; done; done
  export GECAM_ARCHIVE=$L/arc GECAM_C_ARCHIVE=$L/arc
  /usr/bin/time -f "%e s %U cpu-s %M kB" -o out/time.txt $BIN search $DAY $DAY --instrument $I >/dev/null 2>search.err; RC=$?
  P=$(ls -d data/*/ 2>/dev/null | head -1)$Y/$M/$D
  if [ $n -eq 0 ] || [ $RC -ne 0 ] || [ ! -e ${P}_hours.json ] || ! $PY $R/reduce_day.py ${P}_signals.json out/${D}_pool.csv.gz out/${D}_vec.jsonl.gz > out/reduce.txt 2>&1; then
    echo "FAILED skipday rc=$RC skipped files $n $TAG $(tail -n 2 search.err | tr '\n' ' ')" > $O/$D.part; echo "$I $DAY FAILED rc=$RC"; continue; fi
  echo "$HH" > out/skipped_hours.txt; basename $BIN > out/bin.txt; cp ${P}_hours.json out/; for x in exposure.json errors.txt; do [ -e ${P}_$x ] && cp ${P}_$x out/; done
  tar cf $O/.$D.tmp -C out . && mv -f $O/.$D.tmp $O/$D.part && mv -f $O/$D.part $O/$D.tar
  echo "$I $DAY without $HH ($n files) $(cat out/time.txt) $(cat out/reduce.txt)"
done < $LIST
echo "skipday $TAG end $(date +%FT%T)"
