#!/bin/bash
# GBM 2018-2020 candidates -> GLM association table glm_assoc_gbm.csv.
#   run_gbm.sh prepare N_CANDIDATES N_DAYS_WITH_CANDIDATES [POOL_ON_CLUSTER]   read and check the pool, make the target list
#   run_gbm.sh fetch     download and associate (about an hour); only when test T6 is wanted
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd); P=/root/guohx/ihep/hxmt-catalog/.venv/bin/python
cd "${WORK:-/root/guohx/ihep/data/round2612/lightning}"
case ${1:-} in
prepare)
  scp -q "lxlogin:${4:-/scratchfs2/gecam/guohx/round2612/gbm/pool_v1.csv}" gbm_pool_v1.csv
  $P -B "$S/gbm_pool_read.py" gbm_pool_v1.csv gbm_pool.csv.gz "$2" "$3"
  $P -B "$S/gbm_targets.py" gbm_pool.csv.gz t_gbm.csv 100000 ;;
fetch)
  nice $P -I "$S/glm_fetch.py" t_gbm.csv g_gbm --blocks 0,-300 --threads 4
  $P -B "$S/glm_trials.py" t_gbm.csv g_gbm tr_gbm.npz
  $P -B "$S/glm_assoc.py" glm_assoc_gbm.csv t_gbm.csv tr_gbm.npz > assoc_gbm.txt ;;
*) sed -n 2,4p "$0"; exit 2 ;;
esac
