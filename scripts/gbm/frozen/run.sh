#!/bin/bash
# Frozen Fermi/GBM run: one job per month, one tar per month (file count on /scratchfs2 is limited).
#
#   run.sh setup      data root with links, list of searchable days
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
  mkdir -p "$RUN"/{root/poshist,months,logs}
  for y in $(seq "${FIRST:0:4}" 2020); do ln -sfn "$MIRROR/$y" "$RUN/root/$y"; done
  ln -sfn "$MIRROR/BGO" "$RUN/root/BGO"
  for f in "$MIRROR"/poshist/*.fit "$EXTRA"/*/*/tte/glg_poshist_all_*.fit "$EXTRA"/poshist/glg_poshist_all_*.fit; do
    [ -e "$f" ] && ln -sfn "$f" "$RUN/root/poshist/"; done
  FERMI_GBM_DIR=$RUN/root bash "$here/../../cluster/gbm_days.sh" "$RUN/days.txt" "$FIRST" "$LAST" ;;
submit)
  queued=$(hep_q -u "$USER" | grep 'month.sh' )
  room=$((MAXJOBS - $(echo "$queued" | grep -c 'month.sh')))
  cut -c1-7 "$RUN/days.txt" | sort | uniq -c | while read -r n m; do
    [ "$room" -le 0 ] && break
    [ "$(count_done "$m")" -eq "$n" ] && continue
    echo "$queued" | grep -q "month.sh $m" && continue
    hep_sub -g hxmt -mem "$MEM" -o /dev/null -e /dev/null "$here/month.sh" -argu "$m" | tail -1
    room=$((room-1))
  done ;;
status) status ;;
catalog) status || exit 1; hep_sub -g hxmt -mem 8000 -o /dev/null -e /dev/null "$here/catalog.sh" ;;
*) sed -n '2,11p' "$0"; exit 2 ;;
esac
