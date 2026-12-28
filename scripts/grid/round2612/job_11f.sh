#!/bin/bash
# $1 tar of prefiltered packs, $2 satellite dir, $3 instrument, $4 tag : search and vet, node-local, one tar
R=/scratchfs2/gecam/guohx/round2612/grid; T=$(mktemp -d /tmp/grid11f.XXXX) || exit 1; trap "rm -rf $T" EXIT; exec > $R/logs/f_$4.txt 2>&1
cd $T; cp $R/blink_v23 blink; export GRID_DAILY_ARCHIVE=$T/arch; tar xf $R/$1
for f in $(find . -name '20*.npz' | sort); do d=$(basename $f .npz); D=${d:0:4}-${d:4:2}-${d:6:2}
  /scratchfs2/gecam/guohx/venv/bin/python $R/unpack.py $f $T/arch $2 >/dev/null; ./blink search $D $D --instrument $3 </dev/null 2>&1 | grep -iE 'error|panic'; ./blink vet $D $D --instrument $3 --max-fa 20 </dev/null 2>&1 | grep -iE 'panic|[1-9][0-9]* candidates'; rm -rf $T/arch; done
tar czf $R/out/f_$4.tgz data; echo "DONE $(find data -name '*_signals.json' | wc -l)"
