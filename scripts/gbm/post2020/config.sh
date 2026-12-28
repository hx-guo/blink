# Days after the end of the mirror (2020-12-31): fetch from HEASARC, search, vet, delete.
W=/scratchfs2/gecam/guohx/round2612/gbm
RUN=${RUN:-$W/y2021}            # stage/ (raw files, temporary), out/ (one tar per day), log/
BLINK=$W/blink_v4               # release binary, the same as for 2012-2020
MIRROR=/hxmtfs/data/Fermi_GBM   # for the last hour before FIRST
FIRST=${FIRST:-2021-01-01}
LAST=${LAST:-2021-12-31}
STREAMS=2                       # connections to HEASARC
MAX_FILES=500; MAX_MB=50000     # raw data on disk at any time
NEXT_FILES=55; NEXT_MB=2500     # room that must be free before another day is fetched
MAXJOBS=8
MINUTES=40                      # one batch; the login node removes long processes
export GBM_BGO_ONLY=1
URL=https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/daily
stage() { echo "$RUN/stage/${1//-//}/current"; }
plus() { date -u -d "$1 $2 day" +%F; }
