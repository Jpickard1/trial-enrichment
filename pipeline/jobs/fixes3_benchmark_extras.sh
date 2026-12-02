#!/usr/bin/env bash
# PRISM_FIXES_REPORT_3, job chain D: the benchmark-side analyses the paper also quotes, on the v2
# labels and retained rows.  Starts when chain B (jobs/fixes3_benchmark.sh) has finished.
#   ethos_hourleak     ETHOS probed on its pre-correction embeddings (cut at "stamped at or before t_k")
#   prism_floorhr      PRISM's recipe on measure features recomputed at the last completed clock hour
#   prism249_lgbm_reg  PRISM's features under the 231-column store's tree regularisation
#   sepsis cohort      every benchmark model re-scored on suspected-infection rows; paired deltas there
#   token density      PRISM-vs-model margin by context truncation
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/data/nguyenha/miniforge3/envs/bench/bin/python; P="nice -n 19 $PY -B"; V=/data/nguyenha/bfm/mgb_bench_v2; O=/data/nguyenha/bfm/mgb_bench
export BENCH_ROOT=$V PYTHONDONTWRITEBYTECODE=1 POLARS_MAX_THREADS=8 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 BENCH_METRICS_FAST=1 BENCH_METRICS_JOBS=16 MPLBACKEND=Agg
until grep -q "BENCHMARK CHAIN DONE" $V/fixes3_benchmark.log; do sleep 60; pgrep -f fixes3_benchmark.sh > /dev/null || break; done
grep -q "BENCHMARK CHAIN DONE" $V/fixes3_benchmark.log || { echo "CHAIN B DID NOT FINISH"; exit 1; }
$P reindex_embeddings.py --old-root $O --src embeddings_hourleak/ethos --name ethos_hourleak > $V/reindex_hourleak.log 2>&1
BENCH_HORIZONS=6,24 $P run_embeddings.py ethos_hourleak > $V/probe_ethos_hourleak.log 2>&1 || echo "FAILED ethos_hourleak"
for s in mgb mimic eicu; do BENCH_FLOOR_HOUR=1 $P features_prism.py $s > $V/feat_prism_floorhr_$s.log 2>&1 || echo "FAILED floorhr features $s"; done
BENCH_HORIZONS=6,24 $P run_prism_heads249.py prism_floorhr prism249_lgbm_reg > $V/heads_extras.log 2>&1 || echo "FAILED heads extras"
[ -e $V/token_density ] || ln -s $O/token_density $V/token_density
$P report.py > $V/report2.log 2>&1 || echo "FAILED report"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
BENCH_HORIZONS=6,24 $P paired_delta_auroc_framec.py --jobs 16 > $V/paired_delta.log 2>&1 || echo "FAILED paired"
cp $V/results/paired_delta_auroc_framec.csv $V/results/paired_delta_auroc_framec_v2.csv
BENCH_HORIZONS=6,24 $P paired_delta_auroc_framec.py --cohort sepsis --jobs 16 > $V/paired_delta_sepsis.log 2>&1 || echo "FAILED paired sepsis"
BENCH_HORIZONS=6,24 $P cohort_metrics.py --cohort sepsis --models prism prism_full_bench prism249_lr lab_baseline medstab_official ethos genhpf cehrbert cehrgpt bag_of_codes --jobs 16 > $V/cohort_metrics_sepsis.log 2>&1 || echo "FAILED cohort metrics"
BENCH_HORIZONS=6,24 $P token_density_report.py > $V/token_density_report.log 2>&1 || echo "FAILED token density"
$P fig_cfm_paired_framec.py > $V/fig_cfm.log 2>&1 || echo "FAILED fig cfm"
echo "EXTRAS CHAIN DONE $(date)"
