#!/bin/bash
# worker $1 of $2: packs -> FITS -> search, one day at a time
R=/scratchfs2/gecam/guohx/round2612/grid; T=$(mktemp -d /tmp/grid11b.XXXX) || exit 1; trap "rm -rf $T" EXIT
exec > $R/logs/s11b_$4_$1.txt 2>&1
cd $T; cp $R/blink_v20 blink; export GRID_DAILY_ARCHIVE=$T/arch; k=0
for f in $(cat $R/$3); do
  if [ $((k % $2)) -eq $1 ]; then d=$(basename $f .npz); D=${d:0:4}-${d:4:2}-${d:6:2}
    /scratchfs2/gecam/guohx/venv/bin/python $R/unpack.py $f $T/arch GRID-11B && ./blink search $D $D --instrument grid11b < /dev/null 2>&1 | tail -1; rm -rf $T/arch; fi; k=$((k+1)); done
tar czf $R/out/s11b_$4_$1.tgz data; echo "DONE $(find data -name '*_signals.json' | wc -l)"
