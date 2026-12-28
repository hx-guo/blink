#!/bin/bash
# HXMT regression of search, exposure, vet and catalog on a fixed set of days (hxmt_days.txt).
# See README.md. Runs on the IHEP cluster:
#   regress.sh submit BLINK RUN_DIR     one farm job per day, and one for the list of hxmt_vet_list.csv
#   regress.sh finish RUN_DIR           all days there? catalog, checksums, comparison with the reference
#   regress.sh day BLINK RUN_DIR N      the farm job (N = ProcId, line of hxmt_days.txt)
set -euo pipefail
HERE=${REGRESS_HOME:-$(cd "$(dirname "$(readlink -f "$0")")" && pwd)}
REF=${REGRESS_REF:-/scratchfs2/gecam/guohx/round2612/hxmt/regression/ref-main}
DAYS=$HERE/hxmt_days.txt
SLUG=Insight-HXMT_HE

day_list() { awk '!/^#/ && NF {print $1}' "$DAYS"; }

# name, size and modification time of the 1K and 1B files of a day: the archive can be reprocessed
inputs() {
  local ymd=${1//-/} y=${1:0:4} m=${1:5:2}
  { ls -d /hxmt/work/HXMT-DATA/1K/Y"$y$m"/"$ymd"-*/ | while read -r d; do
      find "$d" -maxdepth 1 -type f \( -name '*_HE-Evt_*' -o -name '*_Orbit_*' -o -name '*_Att_*' \) -printf '%f %s %TY-%Tm-%Td\n'; done
    find /hxmtfs/data/Archive_tmp/1B/"$y"/"$ymd"/{0766,1009,1781,0642,0922,1686} -type f -printf '%f %s %TY-%Tm-%Td\n'
  } 2>/dev/null | sort
}

case ${1:-} in
submit)
  blink=$(readlink -f "$2"); mkdir -p "$3/data" "$3/log"; run=$(cd "$3" && pwd)
  cp "$DAYS" "$run/days.txt"; md5sum "$blink" > "$run/blink.md5"
  PATH=/afs/ihep.ac.cn/soft/common/sysgroup/hep_job/bin:$PATH
  # a farm job runs a spooled copy of the script, so it is told where the kit is
  hep_sub -g "${REGRESS_GROUP:-gecam}" -mem "${REGRESS_MEM:-8000}" -o /dev/null -e /dev/null \
    "$HERE/job_regress.sh" -argu "$HERE" "$blink" "$run" "%{ProcId}" -n "$(($(day_list | wc -l) + 1))"
  ;;
day)
  blink=$2; run=$3; day=$(day_list | sed -n "$(($4 + 1))p")
  cd "$run"
  if [[ -z $day ]]; then  # the job after the last day
    mkdir -p vet_list
    exec > log/vet_list.log 2>&1
    "$blink" vet --list "$HERE/hxmt_vet_list.csv" -o vet_list/vet_list.csv --instrument hxmt-he
    echo "DAY_DONE vet_list"
    exit 0
  fi
  p=data/$SLUG/${day:0:4}/${day:5:2}/${day//-/}
  exec > "log/$day.log" 2>&1
  echo "host $(hostname) start $(date -u +%FT%TZ)"
  inputs "$day" > "log/$day.inputs"
  T='/usr/bin/time -f %C|%e_s|%M_KB'
  $T "$blink" search "$day" "$day" --instrument hxmt-he
  $T "$blink" vet "$day" "$day" --instrument hxmt-he
  # `blink exposure` must give what the search wrote
  if [[ -f ${p}_exposure.json ]]; then
    cp "${p}_exposure.json" "log/$day.exposure"
    $T "$blink" exposure "$day" "$day" --force --instrument hxmt-he
    cmp "log/$day.exposure" "${p}_exposure.json" && rm "log/$day.exposure"
  fi
  echo "DAY_DONE $day $(date -u +%FT%TZ)"
  ;;
finish)
  run=$(cd "$2" && pwd); cd "$run"
  bad=0
  while read -r day; do
    grep -q "^DAY_DONE $day" "log/$day.log" 2>/dev/null || { echo "NOT DONE: $day (log/$day.log)"; bad=1; }
  done < <(day_list; echo vet_list)
  [[ $bad -eq 0 ]] || exit 2
  blink=$(awk '{print $2}' blink.md5); md5sum -c --quiet blink.md5
  rm -rf catalog
  "$blink" catalog --out-dir catalog --data data --instrument hxmt-he 2>&1 | tee log/catalog.log
  python3 "$HERE/compare.py" sums "$run" > SUMS
  if [[ $run == "$(readlink -f "$REF")" ]]; then echo "this run is the reference"; exit 0; fi
  python3 "$HERE/compare.py" diff "$REF" "$run"
  ;;
*) sed -n 2,6p "$0"; exit 1 ;;
esac
