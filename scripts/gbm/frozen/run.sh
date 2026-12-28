#!/bin/bash
# Frozen Fermi/GBM run: one job per month, one tar per month (file count on /scratchfs2 is limited).
#
#   run.sh setup      list of searchable days
#   run.sh submit     submit unfinished months, at most MAXJOBS in the queue; repeat until `status` is complete
#   run.sh status     days done per month against the list; exit 1 while anything is missing
#   run.sh catalog    refuses to start unless status is complete; then WWLLN-free catalogue in one job
#
# Restart-safe: a month job unpacks its own tar and only does the days that are missing.
here=$(cd "$(dirname "$0")" && pwd); . "$here/config.sh"
export PATH=/afs/ihep.ac.cn/soft/common/sysgroup/hep_job/bin:$PATH
count_done() { tar tf "$RUN/months/$1.tar" 2>/dev/null | grep -c '_done$'; }
status() {
  local want=0 have=0 bad=0
  while read -r n m; do h=$(count_done "$m"); want=$((want+n)); have=$((have+h))
    [ "$h" -eq "$n" ] || { echo "$m $h/$n"; bad=1; }; done < <(cut -c1-7 "$RUN/days.txt" | sort | uniq -c)
  echo "days $have/$want"; return $bad
}
case $1 in
setup)
  mkdir -p "$RUN"/{months,logs}
  L=$(mktemp -d); trap 'rm -rf "$L"' EXIT; make_root "$L"
  FERMI_GBM_DIR=$L bash "$here/../../cluster/gbm_days.sh" "$RUN/days.txt" "$FIRST" "$LAST" ;;
submit)
  queued=$(hep_q -u "$USER" | grep 'gbm_month.sh' )
  hep_q -u "$USER" | grep -q 'jobs;' || { echo "hep_q gave no answer, nothing submitted"; exit 1; }
  room=$((MAXJOBS - $(echo "$queued" | grep -c 'gbm_month.sh')))
  cut -c1-7 "$RUN/days.txt" | sort | uniq -c | while read -r n m; do
    [ "$room" -le 0 ] && break
    [ "$(count_done "$m")" -eq "$n" ] && continue
    echo "$queued" | grep -q "gbm_month.sh $m" && continue
    hep_sub -g hxmt -mem "$MEM" -o /dev/null -e /dev/null "$here/gbm_month.sh" -argu "$m" | tail -1
    room=$((room-1))
  done ;;
status) status ;;
catalog) status || exit 1; hep_sub -g hxmt -mem 8000 -o /dev/null -e /dev/null "$here/catalog.sh" ;;
*) sed -n '2,11p' "$0"; exit 2 ;;
esac
