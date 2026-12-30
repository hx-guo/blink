#!/bin/bash
# usage: val9c.sh <old> <new> : B 2021-01-20 once more, keeping both hours.json, because val9b.sh found them different
R=/scratchfs2/gecam/guohx/round2612/gecam; L=$(mktemp -d ${_CONDOR_SCRATCH_DIR:-/tmp}/gv.XXXX); trap 'rm -rf $L' EXIT
for t in $1 $2; do mkdir -p $L/$t; cd $L/$t; $R/bin/blink_$t search 2021-01-20 2021-01-20 --instrument gecam-b >/dev/null 2>err || tail -2 err; cp $(find data -name '*hours.json') $R/ana/val9/b20210120_$t.json; done; echo DONE
