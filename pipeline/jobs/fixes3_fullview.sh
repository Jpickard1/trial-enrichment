#!/usr/bin/env bash
# PRISM_FIXES_REPORT_3, job chain A: the full-grid view root, screening flags, sepsis rows, then
# the label-sensitivity analyses (C1-C7) of the full-grid models on full grids.  One process at
# a time, <= 16 threads, nice 19.
set -uo pipefail
cd "$(dirname "$0")/.."
P="nice -n 19 /data/nguyenha/miniforge3/envs/bench/bin/python -B"; V=/data/nguyenha/bfm/mgb_bench_v2; F=/data/nguyenha/bfm/mgb_bench_v2_full
export PYTHONDONTWRITEBYTECODE=1 POLARS_MAX_THREADS=16 OMP_NUM_THREADS=1
$P make_full_grid_view.py --src $V --dst $F || exit 1
for s in mgb mimic eicu; do
  BENCH_ROOT=$V $P comparator_flags6h.py $s || exit 1
  BENCH_ROOT=$F $P aux_flags.py $s || exit 1          # every label row; sofa/ is shared with $V
done
BENCH_ROOT=$F $P sepsis_rows.py > $F/sepsis_rows.log 2>&1 || exit 1
BENCH_ROOT=$V $P sepsis_rows.py > $V/sepsis_rows_retained.log 2>&1 || exit 1
POLARS_MAX_THREADS=4 LS_CHUNK=20 BENCH_ROOT=$F $P label_sensitivity.py --jobs 16 > $F/label_sensitivity.log 2>&1 || exit 1
echo "FULLVIEW CHAIN DONE $(date)"
