#!/usr/bin/env bash
# Full Phase 6 pipeline on the test split, in order of importance. Resumable:
# re-running skips finished jobs. Logs to results/logs/phase6.log.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
[ -x "$PY" ] || PY=.venv/bin/python
T5="2000 2001 2002 2003 2004"

$PY scripts/run_experiments.py --exp E1_views
$PY scripts/run_experiments.py --tune-thresholds --methods abl_no_tv abl_no_mat abl_no_sup abl_mse
$PY scripts/run_experiments.py --exp E3_ablation
$PY scripts/run_experiments.py --exp E2_noise
$PY scripts/make_tables.py
$PY scripts/make_figures.py
$PY scripts/run_experiments.py --tune-thresholds --methods enc_fourier5 enc_fourier10 enc_siren
$PY scripts/run_experiments.py --exp E4_encoding E6_seeds --seeds $T5
$PY scripts/make_tables.py
$PY scripts/make_figures.py
echo "PHASE6 DONE"
