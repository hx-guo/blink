#!/bin/bash
# usage: val9.sh <old tag> <new tag> : waits for the build, then clean days (byte comparison) and days with lost event times
R=/scratchfs2/gecam/guohx/round2612/gecam; O=$R/bin/blink_$1; N=$R/bin/blink_$2
for i in 1; do grep -q BUILD_DONE $R/logs/build_$2.out 2>/dev/null && break; sleep 30; done
[ -e $N ] || { echo "no $N"; exit 1; }
L=$(mktemp -d ${_CONDOR_SCRATCH_DIR:-/tmp}/gv.XXXX); trap 'rm -rf $L' EXIT
for x in "gecam-a 2025-05-12" "gecam-a 2025-04-13" "gecam-b 2021-01-20" "gecam-b 2023-10-07" "gecam-b 2021-10-13" "gecam-c 2023-01-24" "gecam-c 2022-09-26" "gecam-c 2023-08-23"; do set -- $x
  for t in o n; do mkdir -p $L/$t; cd $L/$t; rm -rf data; B=$O; [ $t = n ] && B=$N
    /usr/bin/time -f "%e s" -o ../time_$t $B search $2 $2 --instrument $1 >/dev/null 2>err || { echo "$x $t FAILED"; tail -2 err; }; done
  cd $L; n=0; bad=0; for f in $(cd o && find data -type f); do n=$((n+1)); cmp -s o/$f n/$f || { bad=$((bad+1)); echo "  DIFFERS $f"; }; done
  echo "$x files $n differing $bad, only in one: $(diff <(cd o; find data -type f | sort) <(cd n; find data -type f | sort) | grep -c '[<>]'); old $(cat time_o) new $(cat time_n); $(find n/data -name '*signals.json' | xargs md5sum | cut -c1-12) bytes $(find n/data -name '*signals.json' | xargs stat -c %s)"
done
mkdir -p $R/ana/val9
for x in "gecam-a 2025-12-27" "gecam-b 2025-07-08"; do set -- $x; cd $L/n; rm -rf data
  /usr/bin/time -f "%e s %U cpu-s %M kB" -o ../time_n $N search $2 $2 --instrument $1 >/dev/null 2>err || { echo "$x FAILED"; tail -2 err; }
  h=$(find data -name '*hours.json'); cp $h $R/ana/val9/$1_$(basename $h); cp $(find data -name '*exposure.json') $R/ana/val9/$1_${2}_exposure.json; echo "$x whole day, new: $(cat ../time_n)"; done
echo VAL_DONE
