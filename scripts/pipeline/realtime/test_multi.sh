#!/usr/bin/env bash
# Test of the multi-instrument scheduling: run.sh of two instruments at the same time, sharing one
# registry, in a scratch directory. Nothing outside WORK is written.
#
#   test_multi.sh BLINK WORK HXMT_DAYS_DIR
#
# HXMT_DAYS_DIR holds search and vet products of HXMT/HE for 2025-01-04, 2025-09-11, 2026-03-27 and
# 2026-03-30 (layout data/Insight-HXMT_HE/YYYY/MM/). The SVOM/GRM input is made from them: the TGFs
# that both satellites really saw, at the times and places of SVOM. Search, exposure and vet are
# replaced by a no-op; catalog, name and export are the real ones.
set -euo pipefail
BLINK_REAL=$(readlink -f "$1"); mkdir -p "$2"; WORK=$(readlink -f "$2"); DAYS=$(readlink -f "$3")
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
fail() { echo "FAIL: $1"; exit 1; }
ok() { echo "ok: $1"; }

rm -f "$WORK/blink" # a new file: another node may still hold the old one
cat > "$WORK/blink" <<EOF
#!/bin/bash
case \$1 in search|exposure|vet) exit 0 ;; esac
exec $BLINK_REAL "\$@"
EOF
chmod +x "$WORK/blink"
rm -rf "$WORK/run" "$WORK/conf"; mkdir -p "$WORK/run/data" "$WORK/run/registry"
cp -r "$HERE/instruments" "$WORK/conf"
cp -r "$DAYS" "$WORK/run/data/Insight-HXMT_HE"
python3 -I "$HERE/make_cross_test_data.py" "$WORK/run/data"
cat > "$WORK/conf/site.sh" <<EOF
BLINK=$WORK/blink
RUN_DIR=$WORK/run
NAME_EXTRA=--allow-dirty
DEPLOY=""
EOF
REG=$WORK/run/registry
git -C "$REG" init -q 2> /dev/null; git -C "$REG" config commit.gpgsign false; git -C "$REG" config user.name test; git -C "$REG" config user.email test@localhost
echo "Insight-HXMT/HE" > "$REG/public_instruments.txt"
git -C "$REG" add -A; git -C "$REG" commit -qm "public instruments"

both() {
  "$HERE/run.sh" "$WORK/conf/hxmt_he.sh" > "$WORK/hxmt.$1.log" 2>&1 & a=$!
  "$HERE/run.sh" "$WORK/conf/svom_grm.sh" > "$WORK/svom.$1.log" 2>&1 & b=$!
  wait $a || { cat "$WORK/hxmt.$1.log"; fail "run $1 of HXMT"; }
  wait $b || { cat "$WORK/svom.$1.log"; fail "run $1 of SVOM"; }
  sleep 1 # run stamps have a resolution of 1 s
}
count() { python3 -I -c 'import csv, sys; r = [x for x in csv.DictReader(open(sys.argv[1])) if len(sys.argv) < 4 or x[sys.argv[2]] == sys.argv[3]]; print(len(r))' "$@"; }

# 1. SVOM is not public: no names for it, no trace of it in the public export
both 1
n=$(count "$REG/names.csv")
[[ $n -gt 0 ]] || fail "HXMT got no names"
[[ $(count "$REG/detections.csv" instrument SVOM/GRM) -eq 0 ]] || fail "a private instrument was named"
! grep -rqiE 'svom|grm' "$WORK/run/site/data/" || fail "SVOM in the public export"
! find "$WORK/run/site/data/" | grep -qi svom || fail "SVOM in the file names of the public export"
grep -q 'SVOM/GRM' "$WORK/run/site-internal/data/index.json" || fail "SVOM missing from the internal export"
ok "SVOM private: $n names, all of HXMT; public export has HXMT only, internal export has both"

# 2. the same runs again change nothing
both 2
[[ $(count "$REG/names.csv") -eq $n ]] || fail "a second run issued names"
ok "second run: no new names"

# 3. SVOM becomes public (in this test registry only): the common TGFs keep the HXMT names
echo "SVOM/GRM" >> "$REG/public_instruments.txt"
git -C "$REG" commit -qam "test: SVOM public"
both 3
want=$(grep -c . "$WORK/run/data/SVOM_GRM/expected_pairs.csv"); want=$((want - 1))
python3 -I - "$REG" "$WORK/run/data/SVOM_GRM/expected_pairs.csv" <<'EOF' || exit 1
import csv, sys
det = list(csv.DictReader(open(sys.argv[1] + '/detections.csv')))
name = {(d['instrument'], d['start']): d['name'] for d in det}
assert len({(d['name'], d['instrument']) for d in det}) == len(det), 'a name twice for one instrument'
bad = 0
for p in csv.DictReader(open(sys.argv[2])):
    a, b = name.get(('Insight-HXMT/HE', p['hxmt_start'])), name.get(('SVOM/GRM', p['svom_start']))
    good = a is not None and b is not None and (a == b) == (p['same'] == '1')
    print('  ', p['hxmt_start'], a, b, 'same' if a == b else 'different', '' if good else '<-- WRONG')
    bad += not good
sys.exit(bad > 0)
EOF
ok "$want pairs named as expected"
[[ -z $(git -C "$REG" status --porcelain) ]] || fail "uncommitted registry"
python3 -I "$HERE/../check_registry.py" "$REG" HEAD~1 || fail "registry check"

# 4. two processes naming at the same time never clash: 5 more rounds, the registry stays valid
for k in 4 5 6 7 8; do both "$k"; done
[[ $(python3 -I -c 'import csv, sys; n = [r["name"] for r in csv.DictReader(open(sys.argv[1]))]; print(len(n) - len(set(n)))' "$REG/names.csv") -eq 0 ]] || fail "repeated names"
[[ $(find "$WORK/run/web" -mindepth 1 -maxdepth 1 -type d | wc -l) -eq 2 ]] || fail "old exports left behind"
ok "8 rounds of two instruments in parallel"
echo "ALL PASSED"
