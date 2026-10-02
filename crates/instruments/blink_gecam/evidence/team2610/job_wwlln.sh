#!/bin/bash
# usage: job_wwlln.sh <selection.csv> <workdir> <NAME e.g. GECAM-B> <instrument e.g. gecam-b>
set -u
SEL=$1; W=$2; NAME=$3; INST=$4
G=/scratchfs2/gecam/guohx/team2610/gecam
PY=/scratchfs2/gecam/guohx/venv/bin/python
rm -rf $W && mkdir -p $W && cd $W
$PY $G/make_wwlln_input.py $SEL $W $NAME
export WWLLN_DB_PATH=/gecamfs/Exchange/GSDC/missions/AEfiles/WWLLN.db
$G/run_v4/blink wwlln --instrument $INST 2> wwlln.err
echo WW_EXIT=$?
$PY - <<EOF
import json, csv
t = json.load(open("tgfs.json"))
with open("assoc.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["start", "associated", "coincidence_probability", "in_coverage"])
    for x in t:
        L = x["lightning"]
        w.writerow([x["signal"]["start"], int(bool(L.get("associated"))), L.get("coincidence_probability"),
                    L.get("in_coverage", True)])
print("assoc rows", len(t))
EOF
rm -rf data
echo DONE
