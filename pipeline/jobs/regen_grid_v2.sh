#!/usr/bin/env bash
# Regenerate SOFA, labels and the sampled grid from scratch with the current code (2026-10-13).
#
# The grid under /data/nguyenha/bfm/mgb_bench was frozen by realign_labels.py / realign_labels_12h.py
# so that stored foundation-model embeddings stayed aligned; it is no longer what make_labels.py
# produces (PRISM_TASK_AUDIT.md, Discrepancy 9).  This chain rebuilds everything PRISM needs into a
# SEPARATE root, so the frozen outputs the current draft cites are left untouched:
#   harmonized/mgb, harmonized/mimic   symlinks to the old root (unchanged inputs)
#   harmonized/eicu                    adults only (filter_min_age.py)
#   sofa/, labels/                     current sofa6h.py + make_labels.py, both censoring conventions
# No realign step is run.  The stored FM embeddings are NOT aligned to this grid.
set -eu
cd "$(dirname "$0")/.."
OLD=${OLD_BENCH_ROOT:-/data/nguyenha/bfm/mgb_bench}
export BENCH_ROOT=${BENCH_ROOT:-/data/nguyenha/bfm/mgb_bench_v2}
export POLARS_MAX_THREADS=${POLARS_MAX_THREADS:-8} PYTHONDONTWRITEBYTECODE=1
PY=${PY:-/data/nguyenha/miniforge3/envs/bench/bin/python}
[ "$BENCH_ROOT" != "$OLD" ] || { echo "BENCH_ROOT must differ from the frozen root"; exit 1; }
mkdir -p "$BENCH_ROOT/harmonized"
for s in mgb mimic; do [ -e "$BENCH_ROOT/harmonized/$s" ] || ln -s "$OLD/harmonized/$s" "$BENCH_ROOT/harmonized/$s"; done
[ -e "$BENCH_ROOT/harmonized/eicu/patients.parquet" ] || $PY -B filter_min_age.py eicu "$OLD" > "$BENCH_ROOT/filter_min_age_eicu.log" 2>&1
for s in mgb mimic eicu; do
  echo "=== $(date '+%H:%M:%S') sofa6h $s";  nice $PY -B sofa6h.py $s > "$BENCH_ROOT/sofa_$s.log" 2>&1
  echo "=== $(date '+%H:%M:%S') labels $s";  nice $PY -B make_labels.py $s > "$BENCH_ROOT/labels_$s.log" 2>&1
  LABEL_CENSOR=observed nice $PY -B make_labels.py $s > "$BENCH_ROOT/labels_${s}_obscens.log" 2>&1
done
echo "=== $(date '+%H:%M:%S') DONE"
