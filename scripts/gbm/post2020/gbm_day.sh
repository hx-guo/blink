#!/bin/bash
# Search and vet one fetched day ($1) on the node's disk; result out/YYYY-MM-DD.tar.
. "${CONFIG:-/scratchfs2/gecam/guohx/round2612/gbm/scripts_frozen/gbm/post2020/config.sh}"
d=$1; k=${d//-/}; L=${_CONDOR_SCRATCH_DIR:-/tmp}/gd.$$; mkdir -p "$L/root/poshist" && cd "$L" || exit 1; trap 'rm -rf "$L"' EXIT
ln -s "$MIRROR/BGO" root/BGO; for y in 2020; do ln -s "$MIRROR/$y" root/$y; done
for y in $(ls "$RUN/stage"); do ln -sfn "$RUN/stage/$y" "root/$y"; done
export FERMI_GBM_DIR=$L/root
{ # every file must be whole: FITS checksums written by the producer
  /scratchfs2/gecam/guohx/venv/bin/python - "$(stage "$d")" <<'P' || { echo "== $d: bad files removed, fetched again in the next batch"; rm -f "$(stage "$d")/ok"; exit 1; }
import glob, os, sys, warnings
from astropy.io import fits
bad = 0; n = 0
for p in sorted(glob.glob(sys.argv[1] + "/*.fit*")):
    n += 1
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with fits.open(p, checksum=True) as h:
                for x in h: x.data
    except Exception as e:
        bad += 1; print("BAD", p, repr(e)[:200]); os.remove(p)
print("files", n, "bad", bad); sys.exit(bad > 0 or n == 0)
P
  "$BLINK" search "$d" "$d" --workers 1 --worker 0 --instrument fermi-gbm &&
  "$BLINK" vet "$d" "$d" --workers 1 --worker 0 --max-fa 20 --instrument fermi-gbm
} > log 2>&1; e=$?
p=data/Fermi_GBM/${d:0:4}/${d:5:2}/$k
[ $e -eq 0 ] && for x in signals hours exposure vet; do [ -s "${p}_$x.json" ] || { echo "no $x" >> log; e=1; }; done
if [ $e -eq 0 ]; then mv log "${p}_log"; tar cf "$RUN/out/.$d.tar.$$" data && mv "$RUN/out/.$d.tar.$$" "$RUN/out/$d.tar"
else { echo "== $d"; tail -20 log; } >> "$RUN/log/$d.log"; fi
