#!/usr/bin/env bash
# Report 3 step 3 completed with Delphi-2M: probes the re-extracted MGB Delphi-2M embedding on the
# retained benchmark rows (fold_bench), then reruns everything in the benchmark root whose output
# depends on the foundation-model set: scores, paired deltas (BH within family, so every q-value of
# the family changes), the suspected-infection re-scoring, the token-density margins and the figure.
# Embedding: embed_delphi.py on the frozen root's grid -> reindex_embeddings.py (see report 3 addendum).
# One process at a time, <= 16 threads, nice 19.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/data/nguyenha/miniforge3/envs/bench/bin/python}; P="nice -n 19 $PY -B"; V=${V:-/data/nguyenha/bfm/mgb_bench_v2}
export BENCH_ROOT=$V PYTHONDONTWRITEBYTECODE=1 POLARS_MAX_THREADS=8 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 BENCH_METRICS_FAST=1 BENCH_METRICS_JOBS=16 MPLBACKEND=Agg
[ -e $V/embeddings/delphi/mgb.npz ] || { echo "NO MGB DELPHI EMBEDDING"; exit 1; }
BENCH_HORIZONS=6,24 $P run_embeddings.py delphi > $V/probe_delphi.log 2>&1 || { echo "PROBE FAILED delphi"; exit 1; }
$P report.py > $V/report_delphi.log 2>&1 || echo "FAILED report"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
BENCH_HORIZONS=6,24 $P paired_delta_auroc_framec.py --jobs 16 > $V/paired_delta_delphi.log 2>&1 || echo "FAILED paired"
cp $V/results/paired_delta_auroc_framec.csv $V/results/paired_delta_auroc_framec_v2.csv
BENCH_HORIZONS=6,24 $P paired_delta_auroc_framec.py --cohort sepsis --jobs 16 > $V/paired_delta_sepsis_delphi.log 2>&1 || echo "FAILED paired sepsis"
BENCH_HORIZONS=6,24 $P cohort_metrics.py --cohort sepsis --models prism prism_full_bench prism249_lr lab_baseline medstab_official ethos genhpf cehrbert cehrgpt delphi bag_of_codes --jobs 16 > $V/cohort_metrics_sepsis_delphi.log 2>&1 || echo "FAILED cohort metrics"
BENCH_HORIZONS=6,24 $P token_density_report.py > $V/token_density_report_delphi.log 2>&1 || echo "FAILED token density"
$P fig_cfm_paired_framec.py > $V/fig_cfm_delphi.log 2>&1 || echo "FAILED fig cfm"
echo "DELPHI CHAIN DONE $(date)"
