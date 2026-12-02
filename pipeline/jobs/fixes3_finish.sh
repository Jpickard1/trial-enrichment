#!/usr/bin/env bash
# PRISM_FIXES_REPORT_3, last chain: runs when chains C and D are done.
#   full view: paired PRISM vs single-measure LR (the only pair with predictions there)
#   benchmark root: cohort table
set -uo pipefail
cd "$(dirname "$0")/.."                      # this checkout, not ~/MGB-main
PY=${PY:-/data/nguyenha/miniforge3/envs/bench/bin/python}; P="nice -n 19 $PY -B"; V=${V:-/data/nguyenha/bfm/mgb_bench_v2}; F=${F:-/data/nguyenha/bfm/mgb_bench_v2_full}
export PYTHONDONTWRITEBYTECODE=1 POLARS_MAX_THREADS=8 OMP_NUM_THREADS=1 PAIRED_CHUNK=20
until grep -q "DOWNSTREAM CHAIN DONE" $V/fixes3_downstream.log && grep -q "EXTRAS CHAIN DONE" $V/fixes3_extras.log; do sleep 60; pgrep -f "fixes3_downstream.sh|fixes3_benchmark_extras.sh" > /dev/null || break; done
BENCH_ROOT=$F BENCH_HORIZONS=6,24 $P paired_delta_auroc_framec.py --jobs 3 > $F/logs/paired_lab.log 2>&1 || echo "FAILED paired lab (full view)"
BENCH_ROOT=$V $P framec_supp_analyses.py cohort > $V/cohort.log 2>&1 || echo "FAILED cohort (benchmark root)"
echo "FINISH CHAIN DONE $(date)"
