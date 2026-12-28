#!/bin/bash
# Unpack all months on the node's disk and write the catalogue with the train threshold from the pool.
export CONFIG=${CONFIG:-/scratchfs2/gecam/guohx/round2612/gbm/scripts_frozen/gbm/frozen/config.sh}; . "$CONFIG"
L=${_CONDOR_SCRATCH_DIR:-/tmp}/gbmc.$$; mkdir -p "$L" && cd "$L" || exit 1
for t in "$RUN"/months/*.tar; do tar xf "$t"; done
want=$(wc -l < "$RUN/days.txt"); have=$(find data -name '*_done' | wc -l)
{ [ "$have" -eq "$want" ] || { echo "only $have of $want days"; exit 1; }
  echo "{\"max_false_positive_per_year\": $MAX_FA, \"vetoes\": $VETOES}" > selection.json
  "$BLINK" catalog --out-dir cat --instrument fermi-gbm --selection selection.json && cp -r cat "$RUN/"
} > "$RUN/logs/catalog.log" 2>&1
rm -rf "$L"
