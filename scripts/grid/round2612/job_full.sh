#!/bin/bash
# worker $1 of $2, instrument $3, day list $4: full search with blink_v20, node-local, one tar
R=/scratchfs2/gecam/guohx/round2612/grid; T=$(mktemp -d /tmp/gridfull.XXXX) || exit 1; trap "rm -rf $T" EXIT
exec > $R/logs/full_$3_$1.txt 2>&1
cd $T; cp $R/blink_v20 ./blink
awk "(NR-1)%$2==$1" $R/$4 | while read d; do ./blink search $d $d --instrument $3 < /dev/null 2>&1 | tail -1; done
tar czf $R/out/full_$3_$1.tgz data; echo "DONE $(find data -name '*_signals.json' | wc -l) of $(awk "(NR-1)%$2==$1" $R/$4 | wc -l)"
