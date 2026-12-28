#!/bin/bash
# usage: smoke.sh <binary_tag> <instrument> <YYYY-MM-DD> [old_run_dir]
# search one day on local disk, reduce, compare with run_v4's pool row by row
R=/scratchfs2/gecam/guohx/round2612/gecam; V4=/scratchfs2/gecam/guohx/team2610/gecam/run_v4
PY=/scratchfs2/gecam/guohx/venv/bin/python
L=$(mktemp -d ${_CONDOR_SCRATCH_DIR:-/tmp}/gs.XXXX); trap 'rm -rf $L' EXIT; cd $L
D=${3//-/}; Y=${3:0:4}; M=${3:5:2}
echo "== $1 $2 $3 $(hostname) $(date +%FT%T)"
/usr/bin/time -f "search %e s %U cpu-s %M kB" $R/bin/blink_$1 search $3 $3 --instrument $2 >/dev/null 2>err.txt; echo rc=$?; tail -4 err.txt
P=$(ls -d data/*/)$Y/$M/$D
ls -la $(ls -d data/*/)$Y/$M
$PY $V4/reduce_day.py ${P}_signals.json p.csv.gz v.gz
OLD=$V4/$2/$Y/${D}
[ -e ${OLD}_pool.csv.gz ] && $PY $R/cmp_pool.py ${OLD}_pool.csv.gz p.csv.gz ${OLD}_hours.json ${P}_hours.json
if [ -n "$4" ]; then
/usr/bin/time -f "vet %e s %U cpu-s %M kB" $R/bin/blink_$1 vet $3 $3 --instrument $2 --max-fa 1e-5 2>&1 | tail -12
fi
$PY - ${P}_exposure.json ${P}_hours.json <<'P'
import json,sys
e=json.load(open(sys.argv[1])); h=json.load(open(sys.argv[2]))
print("exposure live %.1f no_eph %.1f map %.1f | hours searched_seconds %.1f"%(e["live_seconds"],e["no_ephemeris_seconds"],sum(c[2] for c in e["map"]),h["searched_seconds"]))
P
echo SMOKE_DONE
