# Settings of a frozen Fermi/GBM run. Edit, then `run.sh setup`. Every script here reads this file,
# so search and vet always see the same options.
RUN=/scratchfs2/gecam/guohx/round2612/gbm/frozen     # run directory
BLINK=/scratchfs2/gecam/guohx/round2612/gbm/blink    # release binary of the frozen commit
MIRROR=/hxmtfs/data/Fermi_GBM                        # 2012-11 .. 2020-12 (BGO hourly TTE)
EXTRA=/scratchfs2/gecam/guohx/team2610/gbm/gbm_extra # poshist files missing on the mirror
FIRST=2012-11-01
LAST=2020-12-31
MAXJOBS=15                                           # jobs in the queue at once

# Options that change what is found; the user decides (docs/status-2612/gbm.md).
export GBM_BGO_ONLY=1            # 1: the two BGOs only; 0: NaI too where it exists (2017-09 on)
export GBM_OVERFLOW_PAIR_VETO=0  # 1: drop candidates that follow a simultaneous b0/b1 overflow
VET_MAX_FA=1e-5                  # candidates that `blink vet` reviews; not below the catalogue threshold
MEM=2000                         # MB: peak 0.75 GB for BGO only; set 8000 with NaI
