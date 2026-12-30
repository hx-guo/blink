#!/bin/bash
# build and validate in one job. usage: bv.sh <old tag> <new tag>
R=/scratchfs2/gecam/guohx/round2612/gecam
$R/build.sh $R/src/$2.tgz $2 > $R/logs/build_$2.out 2>&1; grep -E "^error|FAILED|panicked" $R/logs/build_$2.out | head; exec $R/val9.sh $1 $2
