#!/bin/bash
# unpack the per-worker tars in node-local space, WWLLN association, catalogue; keep single files only
B=/scratchfs2/gecam/guohx/round2612/svom
W=$(mktemp -d ${TMPDIR:-/tmp}/svomww.XXXXXX); trap 'rm -rf $W' EXIT
cd $W; for t in $B/out_full*/w*.tar; do tar xf $t; done
want=$(wc -l < $B/days_full.txt)
echo "exposure $(find data -name '*_exposure.json' | wc -l) (days without a searched hour have none)"
for k in signals hours vet; do n=$(find data -name "*_$k.json" | wc -l); echo "$k $n / $want"; [ $n -eq $want ] || { echo INCOMPLETE; exit 1; }; done
cp $B/blink_search blink
export WWLLN_DB_PATH=/gecamfs/Exchange/GSDC/missions/AEfiles/WWLLN.db
./blink wwlln --instrument svom-grm 2>&1 | tail -20; ls -la
cp tgfs.json $B/tgfs_v10.json
./blink catalog --out-dir cat --instrument svom-grm 2>&1 | tail -30
tar cf $B/pipeline_catalog_v10.tar cat
/scratchfs2/gecam/guohx/venv/bin/python $B/collect.py $W/data $B
echo WW_DONE
