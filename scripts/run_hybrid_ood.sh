#!/usr/bin/env bash
# Hybrid method (tuning + test runs) and the E8 distribution-shift experiment.
# Resumable: every step skips work that is already done.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
[ -x "$PY" ] || PY=.venv/bin/python

# 1. tune the hybrid's anchor weight (and crack threshold) on val at 16 views
$PY scripts/tune_inr.py --config configs/hybrid_2d.yaml --tag hybrid16 --grid hybrid.w_anchor=0,1e-3,1e-2,1e-1
$PY scripts/freeze_hybrid.py
# 2. per-view-count thresholds (same protocol as every method)
for V in 8 32 64; do
  $PY scripts/tune_inr.py --config configs/hybrid_2d.yaml --tag hybrid_v$V --views $V
done
# 3. hybrid on the standard test split (E1 views, E2 noise)
$PY scripts/run_experiments.py --exp E1_views E2_noise --methods hybrid
# 4. E8 distribution shift, all methods
$PY scripts/run_ood.py
# 5. tables and figures
$PY scripts/make_tables.py
$PY scripts/make_figures.py
echo "HYBRID+OOD DONE"
