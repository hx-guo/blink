# Purity calibration (p_tgf, far)

Method and results: docs/status-2612/selection.md (main checkout).

1. `extract_pools.py`, `gbm_pair_flag.py`, `extract_gecam.py`: candidate pools to npz
2. `run_all.py POOL_DIR OUT_DIR [instrument ...]`: fits, lightning tests, selection options, `calibration.json`
3. `checks.py POOL_DIR SHUFFLE_DIR`: splits, anticoincidence, 2025-26, solar time, shuffled streams
4. `figures.py OUT_DIR FIG_DIR`

`purity.py` is the library: `Calibration(fa, dur, lat, fa_max, dur_edges, lat_edges)`, then `.p()`,
`.fa_gate(P0)`, `.background(P0)`. Needs numpy and matplotlib. `fa` must come from P(X >= k).

`glm_check.py POOL_DIR GLM_ASSOC_CSV` compares `p_tgf` with GOES GLM lightning (table from the lightning line), night and day apart.

`svom_check.py POOL_DIR DAYS_CSV`: burst rule on the admitted SVOM candidates, months, March 2025.

`gbm_check.py POOL_DIR [GLM_ASSOC_CSV]`: GBM fitted before 2016-08, tested later; thresholds fixed in its header before the pool was seen.

`bgwindow_lists.py DATA_DIR LIST_CSV`, `bgwindow.py LIST_CSV OUT_CSV PROCESSES` (cluster), `bgwindow_report.py OUT_CSV...`: check of the
near background windows of the GRB rule against windows 5.5-10 s away. Evaluation only; not part of the selection.
