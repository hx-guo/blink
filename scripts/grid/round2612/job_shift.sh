#!/bin/bash
# $1 src json, $2 dir name, $3 cli instrument, $4 offset s, $5 tag : association at integer-second shifts
R=/scratchfs2/gecam/guohx/round2612/grid; T=$(mktemp -d /tmp/gs.XXXX) || exit 1; trap "rm -rf $T" EXIT; exec > $R/logs/shift_$5.txt 2>&1
export WWLLN_DB_PATH=/gecamfs/Exchange/GSDC/missions/AEfiles/WWLLN.db BLINK_THREADS=4; cd $T; cp $R/blink_v20 blink
/scratchfs2/gecam/guohx/venv/bin/python $R/mkshift.py $R/$1 $2 $T $4
for k in $(seq -6 6); do cd $T/s$k; echo "== $k"; $T/blink wwlln --instrument $3 2>&1 | tail -2; mv tgfs.json $T/t_$k.json; done
cd $T; tar czf $R/out/shift_$5.tgz t_*.json; echo DONE
