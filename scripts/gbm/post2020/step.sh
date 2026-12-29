#!/bin/bash
# One batch on lxlogin: fetch days in order, submit days whose neighbours are there too (vet needs the hours
# across midnight), delete raw files that nothing needs any more.  Run it again until `status` says complete.
#   step.sh run | status
here=$(cd "$(dirname "$0")" && pwd); . "$here/config.sh"
export PATH=/afs/ihep.ac.cn/soft/common/sysgroup/hep_job/bin:$PATH
mkdir -p "$RUN"/{stage,out,log}; touch "$RUN/nodata.txt"
days() { local d=$FIRST; while [[ ! $d > $LAST ]]; do echo "$d"; d=$(plus "$d" 1); done; }
nodata() { grep -q "^$1 " "$RUN/nodata.txt"; }
finished() { [ -s "$RUN/out/$1.tar" ] || nodata "$1"; }
staged() { [ -f "$(stage "$1")/ok" ]; }
ready() { staged "$1" || nodata "$1" || [[ $1 < $FIRST ]]; }

status() {
  local want=0 have=0 empty=0 first=
  for d in $(days); do want=$((want+1)); if nodata "$d"; then empty=$((empty+1)); elif finished "$d"; then have=$((have+1)); else first=${first:-$d}; fi; done
  echo "days $want: done $have, no data on the server $empty, missing $((want-have-empty))${first:+ (first $first)}; stage $(find "$RUN/stage" -type f | wc -l) files $(du -sm "$RUN/stage" | cut -f1) MB"
  [ "$((have+empty))" -eq "$want" ]
}

# All files the server lists for the day, highest version each; every one checked against the server's size.
fetch() {
  local d=$1 dir y url n; dir=$(stage "$d"); y=${d:2:2}${d:5:2}${d:8:2}; url=$URL/${d//-//}/current/
  mkdir -p "$dir"; cd "$dir" || return 1
  local code; code=$(curl -s -m 120 --retry 2 -o index -w '%{http_code}' "$url")
  if [ "$code" = 404 ]; then echo "$d no directory" >> "$RUN/nodata.txt"; cd "$RUN"; rm -r "$dir"; return; fi
  [ "$code" = 200 ] || { echo "$d: listing gave $code"; return 1; }
  grep -oE "glg_(tte_b[01]_${y}_[0-9]{2}z|poshist_all_${y})_v[0-9]{2}\.fit(\.gz)?" index | sort -u |
    awk '{k=$0; sub(/_v[0-9][0-9].*/,"",k); last[k]=$0} END{for(k in last) print last[k]}' | sort > list
  n=$(wc -l < list)
  if ! grep -q tte_b0 list || ! grep -q tte_b1 list || ! grep -q poshist list; then
    echo "$d only $n files on the server" >> "$RUN/nodata.txt"; cd "$RUN"; rm -r "$dir"; return; fi
  export URL_DAY=$url
  xargs -P "$STREAMS" -I{} bash -c '
    [ -f {} ] && exit 0
    want=$(curl -sfI -m 60 --retry 3 "${URL_DAY}{}" | tr -d "\r" | awk "tolower(\$1)==\"content-length:\"{print \$2}")
    [ -n "$want" ] || exit 1
    curl -sf --retry 3 -m 1200 -C - -o {}.part "${URL_DAY}{}"
    have=$(stat -c %s {}.part 2>/dev/null || echo 0)
    [ "$have" -eq "$want" ] && mv {}.part {} && exit 0
    [ "$have" -gt "$want" ] && rm {}.part
    exit 1' < list
  if [ "$(ls | grep -cE '\.fit(\.gz)?$')" -eq "$n" ]; then echo "$n" > ok; rm index list; echo "$d: $n files, $(du -sm . | cut -f1) MB"
  else echo "$d: incomplete, resumes in the next batch"; return 1; fi
}

submit() {
  local q; q=$(hep_q -u "$USER" 2>&1)
  # an answer that is incomplete would make running days look absent and submit them twice
  [ "$(grep -cE '^[0-9]+\.[0-9]+ ' <<< "$q")" -eq "$(sed -nE 's/^([0-9]+) jobs;.*/\1/p' <<< "$q" | head -1)" ] 2>/dev/null || return
  grep -q ERROR <<< "$q" && return
  for d in $(days); do
    finished "$d" && continue
    staged "$d" || continue
    ready "$(plus "$d" -1)" || finished "$(plus "$d" -1)" || continue
    ready "$(plus "$d" 1)" || continue
    grep -q "gbm_day.sh $d" <<< "$q" && continue
    [ "$(grep -c gbm_day.sh <<< "$q")" -lt "$MAXJOBS" ] || return
    hep_sub -g hxmt -mem 2500 -o /dev/null -e /dev/null "$here/gbm_day.sh" -argu "$d" | tail -1
    q="$q
gbm_day.sh $d"
  done
}

# Raw files of a day go when the day and both neighbours are finished.
clean() {
  local p d
  for p in "$RUN"/stage/*/*/*/current/ok; do
    [ -f "$p" ] || continue
    d=$(sed -E 's#.*/([0-9]{4})/([0-9]{2})/([0-9]{2})/current/ok#\1-\2-\3#' <<< "$p")
    { finished "$d" || [[ $d > $LAST ]]; } || continue
    finished "$(plus "$d" -1)" || [[ $(plus "$d" -1) < $FIRST ]] || continue
    finished "$(plus "$d" 1)" || [[ ! $(plus "$d" 1) < $(plus "$LAST" 1) ]] || continue
    rm -r "${p%/current/ok}"
  done
}

case $1 in
status) status ;;
run)
  exec 9> "$RUN/lock"; flock -n 9 || { echo "another batch is running"; exit 0; }
  end=$(( $(date +%s) + MINUTES*60 ))
  while [ "$(date +%s)" -lt "$end" ]; do
    clean; submit; status > /dev/null && break
    next=
    for d in $(days) $(plus "$LAST" 1); do finished "$d" || staged "$d" || { next=$d; break; }; done
    files=$(find "$RUN/stage" -type f | wc -l); mb=$(du -sm "$RUN/stage" | cut -f1)
    if [ -n "$next" ] && { [ -d "$(stage "$next")" ] || [ $((files+NEXT_FILES)) -le $MAX_FILES -a $((mb+NEXT_MB)) -le $MAX_MB ]; }; then
      ( fetch "$next" ) || sleep 30
    else sleep 60; fi
  done
  clean; submit; status ;;
*) sed -n '2,5p' "$0"; exit 2 ;;
esac
