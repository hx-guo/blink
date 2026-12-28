#!/bin/bash
# GBM 2018-2020 pool -> GLM association table glm_assoc_gbm.csv. Needs the frozen GBM months complete; stops otherwise.
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd); P=/root/guohx/ihep/hxmt-catalog/.venv/bin/python
cd /root/guohx/ihep/data/round2612/lightning
G=${1:-/scratchfs2/gecam/guohx/round2612/gbm/frozen}
ssh lxlogin "python3 - $G/months $G/days.txt 2018-01 2020-12" < "$S/gbm_pool_extract.py" > gbm_pool.csv.gz
$P -B "$S/gbm_targets.py" gbm_pool.csv.gz t_gbm.csv 100000
nice $P -I "$S/glm_fetch.py" t_gbm.csv g_gbm --blocks 0,-300 --threads 4
$P -B "$S/glm_trials.py" t_gbm.csv g_gbm tr_gbm.npz
$P -B "$S/glm_assoc.py" glm_assoc_gbm.csv t_gbm.csv tr_gbm.npz > assoc_gbm.txt
