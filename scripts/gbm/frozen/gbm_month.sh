#!/bin/bash
# Search and vet the days of one month ($1 = YYYY-MM) on the node's disk; result: months/$1.tar.
# A day counts as done (marker YYYYMMDD_done) when both commands succeeded and wrote their files.
export CONFIG=${CONFIG:-/scratchfs2/gecam/guohx/round2612/gbm/scripts_frozen/gbm/frozen/config.sh}; . "$CONFIG"
L=${_CONDOR_SCRATCH_DIR:-/tmp}/gbm.$$; mkdir -p "$L" && cd "$L" || exit 1
make_root "$L/root" "$1"; export FERMI_GBM_DIR=$L/root
[ -f "$RUN/months/$1.tar" ] && tar xf "$RUN/months/$1.tar"
save() { tar cf "$RUN/months/.$1.tar.$$" data && mv "$RUN/months/.$1.tar.$$" "$RUN/months/$1.tar"; }
i=0
for d in $(grep "^$1" "$RUN/days.txt"); do
  p=data/Fermi_GBM/${d:0:4}/${d:5:2}/${d//-/}
  [ -f "${p}_done" ] && continue
  { "$BLINK" search "$d" "$d" --workers 1 --worker 0 --instrument fermi-gbm &&
    "$BLINK" vet "$d" "$d" --workers 1 --worker 0 --max-fa "$VET_MAX_FA" --instrument fermi-gbm; } > log 2>&1 &&
    [ -s "${p}_signals.json" ] && [ -s "${p}_hours.json" ] && [ -s "${p}_vet.json" ] && touch "${p}_done" ||
    { echo "== $d"; tail -5 log; } >> "$RUN/logs/$1.log"
  i=$((i+1)); [ $((i % 10)) -eq 0 ] && save "$1"
done
save "$1"; rm -rf "$L"
