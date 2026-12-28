#!/usr/bin/env bash
# One run of the real-time pipeline (S1-S7), meant for cron, e.g. hourly:
#   15 * * * *  /path/to/blink/scripts/pipeline/realtime/run.sh /path/to/config.sh
#
# Searches the last DAYS_BACK days again (the search, exposure and vet skip days whose outputs are
# newer than their data), rebuilds the catalog, names new final events, and publishes the website
# data. Retractions, withdrawn detections, merges and reinstatements of names are never applied here:
# they are reported (NOTIFY) and wait for `blink name ... --apply` by a person.
#
# One configuration per instrument (instruments/*.sh). Instruments that share RUN_DIR and REGISTRY
# may run at the same time: each has its own run lock, logs and archive, and the steps on shared
# things (names, exports) take a lock of their own. An instrument that is not in the registry's
# public_instruments.txt gets no names and is never in the public export; it only appears in the
# internal export (INTERNAL_WEB_DATA).
set -euo pipefail

CONFIG=${1:?usage: run.sh CONFIG}
# shellcheck source=config.example.sh
source "$CONFIG"
HERE=$(cd "$(dirname "$0")" && pwd)

RUN_LOCK=${RUN_LOCK:-$RUN_DIR/.run.lock}
LOG_DIR=${LOG_DIR:-$RUN_DIR/logs}
ARCHIVE=${ARCHIVE:-$RUN_DIR/archive}
LOCK_WAIT=${LOCK_WAIT:-3600}
mkdir -p "$LOG_DIR" "$RUN_DIR/catalogs/$SLUG" "$RUN_DIR/web"
cd "$RUN_DIR"

# one run of an instrument at a time; a run that finds the lock busy just ends
exec 9> "$RUN_LOCK"
flock -n 9 || exit 0

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
LOG="$LOG_DIR/$STAMP.log"
exec > >(tee -a "$LOG") 2>&1

notify() {
  echo "$1"
  if [[ -n "$NOTIFY" ]]; then
    { echo "$1"; echo; echo "log: $LOG"; tail -n 60 "$LOG"; } | bash -c "$NOTIFY" || true
  fi
}
trap 'notify "TGF pipeline $SLUG run $STAMP FAILED at line $LINENO"' ERR

FROM=$(date -u -d "$DAYS_BACK days ago" +%F)
TO=$(date -u +%F)
echo "== $STAMP  $SLUG  $FROM .. $TO"

# S1 search (writes signals, hours and exposure), S5 exposure for days searched before, S2 vet
"$BLINK" search "$FROM" "$TO" --instrument "$INSTRUMENT"
"$BLINK" exposure "$FROM" "$TO" --instrument "$INSTRUMENT"
VET_MAX_FA=""
if [[ -n "${SELECTION:-}" ]]; then # a wider selection needs its candidates vetted
  VET_MAX_FA=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("max_false_positive_per_year", ""))' "$SELECTION")
fi
"$BLINK" vet "$FROM" "$TO" --instrument "$INSTRUMENT" ${VET_MAX_FA:+--max-fa "$VET_MAX_FA"}

# S3-S4 catalog of all days
CATALOG="$RUN_DIR/catalogs/$SLUG/$STAMP"
"$BLINK" catalog --out-dir "$CATALOG" --instrument "$INSTRUMENT" ${SELECTION:+--selection "$SELECTION"}
ln -sfn "$CATALOG" "$RUN_DIR/catalogs/$SLUG/latest"
python3 "$HERE/track_latency.py" "$CATALOG" "${LATENCY:-$RUN_DIR/latency.csv}" --now "$STAMP"

# S4.5 names: safe changes only, and only for public instruments. Names are unique over all
# instruments, so one run at a time reads and writes the registry (the lock file sits next to the
# registry: inside it, `git add -A` would commit it).
PUBLIC=0
instrument_name=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["instrument"])' "$CATALOG/manifest.json")
if grep -qxF "$instrument_name" "$REGISTRY/public_instruments.txt"; then PUBLIC=1; fi
exec 8> "${REGISTRY%/}.lock"
flock -w "$LOCK_WAIT" 8
if [[ $PUBLIC -eq 1 ]]; then
  VERSION="$SLUG/$STAMP"
  # status 3 = changes held for review; the ERR trap must not count it as a failure
  trap - ERR
  set +e
  # shellcheck disable=SC2086
  "$BLINK" name "$CATALOG" --registry "$REGISTRY" --version "$VERSION" --apply-new-only ${NAME_EXTRA:-}
  NAME_STATUS=$?
  set -e
  trap 'notify "TGF pipeline $SLUG run $STAMP FAILED at line $LINENO"' ERR
  if [[ $NAME_STATUS -ne 0 && $NAME_STATUS -ne 3 ]]; then
    notify "TGF pipeline $SLUG run $STAMP: blink name failed with status $NAME_STATUS"
    exit "$NAME_STATUS"
  fi
  if git -C "$REGISTRY" rev-parse --git-dir > /dev/null 2>&1 && [[ -n $(git -C "$REGISTRY" status --porcelain) ]]; then
    git -C "$REGISTRY" add -A
    git -C "$REGISTRY" commit -q -m "name: $VERSION"
    python3 "$HERE/../check_registry.py" "$REGISTRY" HEAD~1
  fi
  if [[ $NAME_STATUS -eq 3 ]]; then
    notify "TGF pipeline $SLUG run $STAMP: name changes held for review. Check the REINSTATE/RETRACT/WITHDRAW/MERGE lines, then run:
    $BLINK name $CATALOG --registry $REGISTRY --version $VERSION --apply"
  fi
else
  echo "$instrument_name is not public: no names"
fi
flock -u 8

# S6 export to a new directory, then switch the served symlink in one rename. An export holds the
# newest catalog of every instrument, so whichever instrument ran last leaves a complete site.
publish() { # publish NAME LINK [blink export options]: catalogs -> web/NAME, LINK -> web/NAME
  local export_dir="$RUN_DIR/web/$1" link=$2 catalogs=()
  shift 2
  for c in "$RUN_DIR"/catalogs/*/latest; do
    [[ -f $c/manifest.json ]] && catalogs+=("$(readlink -f "$c")")
  done
  "$BLINK" export "${catalogs[@]}" --registry "$REGISTRY" --data "$RUN_DIR/data" -o "$export_dir" "$@"
  mkdir -p "$(dirname "$link")"
  ln -sfn "$export_dir" "$link.tmp"
  mv -T "$link.tmp" "$link"
}
exec 7> "$RUN_DIR/.site.lock"
flock -w "$LOCK_WAIT" 7
if [[ $PUBLIC -eq 1 ]]; then
  publish "$STAMP" "$WEB_DATA" --public-only
  EXPORT="$RUN_DIR/web/$STAMP"

  # S7 copy to the web server; only ever the public export
  if [[ -n "${DEPLOY:-}" ]]; then
    rsync -a --delete-after --delay-updates -e "${DEPLOY_SSH:-ssh -o BatchMode=yes}" "$EXPORT/" "$DEPLOY"
    echo "deployed to $DEPLOY"
  fi
fi
if [[ -n "${INTERNAL_WEB_DATA:-}" ]]; then
  publish "internal-$SLUG-$STAMP" "$INTERNAL_WEB_DATA"
fi

# Of the exports (thousands of files each) only the served ones are kept. Older catalogs and logs go
# into one tar per day, archive/YYYYMMDD.tar, compressed once the day is over; KEEP_DAYS of them are kept.
SERVED=$(readlink -f "$WEB_DATA" || true)
SERVED_INTERNAL=$([[ -n "${INTERNAL_WEB_DATA:-}" ]] && readlink -f "$INTERNAL_WEB_DATA" || true)
for d in "$(readlink -f "$RUN_DIR/web")"/*/; do
  d=${d%/}
  [[ -d $d && $d != "$SERVED" && $d != "$SERVED_INTERNAL" ]] && rm -rf "$d"
done
flock -u 7
TODAY=${STAMP%%T*}
mkdir -p "$ARCHIVE"
for f in "$RUN_DIR/catalogs/$SLUG"/*T*Z "$LOG_DIR"/*T*Z.log; do
  [[ -e $f && $f != "$CATALOG" && $f != "$LOG" ]] || continue
  tar -rf "$ARCHIVE/$TODAY.tar" -C "$RUN_DIR" "${f#"$RUN_DIR"/}"
  rm -rf "$f"
done
for t in "$ARCHIVE"/*.tar; do
  [[ -f $t && $t != "$ARCHIVE/$TODAY.tar" ]] && gzip -f "$t"
done
find "$ARCHIVE" -name '*.tar.gz' -mtime "+$KEEP_DAYS" -delete
echo "== done $STAMP"
