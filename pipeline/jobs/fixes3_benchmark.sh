#!/usr/bin/env bash
# PRISM_FIXES_REPORT_3, job chain B: the foundation-model benchmark on the v2 labels, retained rows.
# Waits for the size-matched PRISM fit, then refits every probe and baseline, scores them and runs
# the paired comparisons.  One process at a time, <= 16 threads, nice 19.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/data/nguyenha/miniforge3/envs/bench/bin/python; P="nice -n 19 $PY -B"; V=/data/nguyenha/bfm/mgb_bench_v2
export BENCH_ROOT=$V PYTHONDONTWRITEBYTECODE=1 POLARS_MAX_THREADS=8 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
until grep -q "merged" $V/run_prism_subset.log; do sleep 30; pgrep -f "run_prism.py" > /dev/null || break; done
grep -q "merged" $V/run_prism_subset.log || { echo "PRISM SUBSET FIT DID NOT FINISH"; exit 1; }
export BENCH_HORIZONS=6,24
for m in ethos genhpf cehrbert cehrgpt; do $P run_embeddings.py $m > $V/probe_$m.log 2>&1 || echo "PROBE FAILED $m"; done
$P run_prism_heads249.py prism249_lr lab_baseline > $V/heads228.log 2>&1 || echo "HEADS FAILED"
$P bag_of_codes.py > $V/bag_of_codes.log 2>&1 || echo "BAG FAILED"
# ---- MEDS-Tab (official package, patched 0.2.0): changed tasks re-cut, all 12 tasks refitted
MT=/data/nguyenha/miniforge3/envs/medstab/bin; R=/data/nguyenha/bfm/medstab_official_v2; H=../pipeline_medstab/official
( export PYTHONPATH=/data/nguyenha/bfm/medstab_official/meds_tab_0.2.0_patched/src OMP_NUM_THREADS=8 NTHREAD=8
  for s in mgb mimic eicu; do nice -n 19 $MT/python $H/cache_rows.py --cut floorhr --sites $s --tasks resp_6h resp_24h --root $R || exit 1; done
  nice -n 19 $MT/python $H/fit.py --cut floorhr --sites mgb mimic eicu --jobs 2 --root $R || exit 1
  nice -n 19 $MT/python $H/collect.py --cut floorhr --name medstab_official --sites mgb mimic eicu --root $R --bench-root $V ) > $V/medstab_official_v2.log 2>&1 || echo "MEDSTAB FAILED"
unset BENCH_HORIZONS
$P report.py > $V/report.log 2>&1 || echo "REPORT FAILED"
BENCH_HORIZONS=6,24 $P paired_delta_auroc_framec.py --jobs 16 > $V/paired_delta.log 2>&1 || echo "PAIRED FAILED"
echo "BENCHMARK CHAIN DONE $(date)"
