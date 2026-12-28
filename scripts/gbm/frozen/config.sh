# Settings of a frozen Fermi/GBM run. Edit, then `run.sh setup`. Every script here reads this file,
# so search and vet always see the same options.
RUN=/scratchfs2/gecam/guohx/round2612/gbm/frozen     # run directory
BLINK=/scratchfs2/gecam/guohx/round2612/gbm/blink_vet  # release binary of the frozen commit
MIRROR=/hxmtfs/data/Fermi_GBM                        # 2012-11 .. 2020-12 (BGO hourly TTE)
EXTRA=/scratchfs2/gecam/guohx/team2610/gbm/gbm_extra # poshist files missing on the mirror
FIRST=2012-11-01
LAST=2020-12-31
MAXJOBS=15                                           # jobs in the queue at once

# Options that change what is found; the user decides (docs/status-2612/gbm.md).
export GBM_BGO_ONLY=1            # 1: the two BGOs only; 0: NaI too where it exists (2017-09 on)
# The checks overflow_pair and data_gap are always recorded by `blink vet`; VETOES decides whether `catalog` applies it.
VETOES='[]'                      # '["overflow_pair","data_gap"]' to reject showers and unlisted telemetry gaps
MAX_FA=1e-5                      # catalogue threshold
VET_MAX_FA=1e-5                  # candidates that `blink vet` reviews; not below the catalogue threshold
MEM=2000                         # MB: peak 0.75 GB for BGO only; set 12000 with NaI

# Data root made of links, on local disk: one poshist link per day would cost ~3000 files on /scratchfs2.
make_root() { # $1 = directory, $2 = YYYY-MM or empty for all
  local y f k=${2#20}; k=${k/-/}
  mkdir -p "$1/poshist"
  for y in $(seq "${FIRST:0:4}" "${LAST:0:4}"); do [ -d "$MIRROR/$y" ] && ln -sfn "$MIRROR/$y" "$1/$y"; done
  ln -sfn "$MIRROR/BGO" "$1/BGO"
  for f in "$MIRROR"/poshist/glg_poshist_all_"$k"*.fit "$EXTRA"/*/*/tte/glg_poshist_all_"$k"*.fit "$EXTRA"/poshist/glg_poshist_all_"$k"*.fit; do
    [ -e "$f" ] && ln -sfn "$f" "$1/poshist/"; done
}
