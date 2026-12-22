#!/usr/bin/env bash
# Run the experiments and generate manuscript assets. Set REPS=1 for a smoke test.
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS="${JOBS:-2}"
EXTRA=""
if [ -n "${REPS:-}" ]; then EXTRA="--reps ${REPS}"; fi
export OMP_NUM_THREADS=1

python experiments/real_data/download_data.py
python experiments/simulation/fc_select.py      --jobs "$JOBS" $EXTRA
python experiments/simulation/fc_components.py  --jobs "$JOBS" $EXTRA
python experiments/simulation/clean_eval.py     --jobs "$JOBS" $EXTRA
python experiments/sensitivity/interval_val.py  --jobs "$JOBS" $EXTRA
python experiments/simulation/final_sim.py all  --jobs "$JOBS" $EXTRA
python experiments/ablation/ablation_sens.py    --jobs "$JOBS" $EXTRA
python experiments/real_data/realdata.py        --jobs "$JOBS" $EXTRA
python experiments/real_data/wine.py            --jobs "$JOBS" $EXTRA
python scripts/math_checks.py
python scripts/equivariance_check.py
python scripts/collect_results.py
python scripts/make_tables_figures.py
echo "done: tables and figures in manuscript_assets/"
