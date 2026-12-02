#!/usr/bin/env bash
# PRISM_FIXES_REPORT_3, job chain C: every downstream analysis the paper reports, for the full-grid
# models on full grids (BENCH_ROOT = the full-grid view of make_full_grid_view.py).  Starts when
# chain A (jobs/fixes3_fullview.sh) has finished.  <= 16 threads or single-threaded processes at a
# time, nice 19.  Leakage ablation (legacy 231-column store) is not rerun.
set -uo pipefail
cd "$(dirname "$0")/.."; REPO=$(cd .. && pwd)          # this checkout, not ~/MGB-main
PY=${PY:-/data/nguyenha/miniforge3/envs/bench/bin/python}; P="nice -n 19 $PY -B"
V=${V:-/data/nguyenha/bfm/mgb_bench_v2}; F=${F:-/data/nguyenha/bfm/mgb_bench_v2_full}; L=$F/logs; mkdir -p $L
export BENCH_ROOT=$F PYTHONDONTWRITEBYTECODE=1 BENCH_METRICS_FAST=1 BENCH_METRICS_JOBS=16 PAIRED_CHUNK=20 POLARS_MAX_THREADS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
until grep -q "FULLVIEW CHAIN DONE" $V/fixes3_fullview.log; do sleep 60; pgrep -f fixes3_fullview.sh > /dev/null || break; done
grep -q "FULLVIEW CHAIN DONE" $V/fixes3_fullview.log || { echo "CHAIN A DID NOT FINISH"; exit 1; }
rm -f $F/preds/prism_allrows                                   # only label_sensitivity.py reads it
step () { echo "[$(date +%H:%M)] $*"; }
# ---- 1. per-organ x horizon grids (5 metrics, bootstrap CIs)
step metrics prism; for s in mgb mimic eicu; do $P metrics.py prism $s > $L/metrics_prism_$s.log 2>&1 || echo "FAILED metrics prism $s"; done
# ---- 2. single-measure baseline on the full grid
step lab_baseline; OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 BENCH_HORIZONS=6,24 $P run_prism_heads249.py lab_baseline > $L/lab_baseline.log 2>&1 || echo "FAILED lab_baseline"
for s in mgb mimic eicu; do $P metrics.py lab_baseline $s > $L/metrics_lab_$s.log 2>&1 || echo "FAILED metrics lab $s"; done
# ---- 3. calibration, enrichment, lead time, case mix, early window, sepsis cohort: single-threaded, 15 at a time
step enrichment and supplementary analyses
run () { local tag=$1; shift; POLARS_MAX_THREADS=1 $P "$@" > $L/$tag.log 2>&1 || echo "FAILED $tag"; }
run supp framec_supp_analyses.py censoring early leadtime casemix coverage cohort &
run calibration fig_calibration_framec.py &
run enrich_matched enrichment_framec.py &
run enrich_v2 enrichment_framec_v2.py &
run enrich_v2_si enrichment_framec_v2.py --subset si &
run enrich_v2_lab enrichment_framec_v2.py --model lab_baseline &
run enrich_sepsis enrichment_framec_v2.py --cohort sepsis &
run enrich_sepsis_h72 enrichment_framec_v2.py --cohort sepsis --horizon 72 &
run enrich_sepsis_lab enrichment_framec_v2.py --cohort sepsis --model lab_baseline &
run enrich_sepsis_48h enrichment_framec_v2.py --cohort sepsis_48h &
run enrich_sepsis_seymour enrichment_framec_v2.py --cohort sepsis_seymour &
run enrich_abx_any enrichment_framec_v2.py --cohort abx_any &
run enrich_allicu enrichment_framec_v2.py --cohort all_icu &
run enrich_allicu_h72 enrichment_framec_v2.py --cohort all_icu --horizon 72 &
run enrich_allicu_lab enrichment_framec_v2.py --cohort all_icu --model lab_baseline &
wait
run tradeoff fig_enrichment_tradeoff_framec.py &
run cascade cohort_cascade.py &
wait
step sepsis metrics; $P cohort_metrics.py --cohort sepsis --models prism lab_baseline --jobs 16 > $L/cohort_metrics_sepsis.log 2>&1 || echo "FAILED cohort_metrics"
$P subgroup_auroc.py > $L/subgroup_si.log 2>&1 || echo "FAILED subgroup"
# ---- 4. position-feature ablation (refit) and SHAP ranks of the saved full-grid boosters
step position ablation; OMP_NUM_THREADS=16 BENCH_HORIZONS=6,24 $P run_prism_no_position.py --boosters $REPO/models/prism_mgb_framec_full > $L/no_position.log 2>&1 || echo "FAILED no_position"
# ---- 5. SOFA-feature ablation (refit without / with only the 26 SOFA features; all-features arm = the reported model)
step sofa ablation; OMP_NUM_THREADS=16 BENCH_HORIZONS=6,24 $P $REPO/analysis/ablation/scripts/sofa_ablation.py --arms no_sofa sofa_only --full-model prism --out $F/results > $L/sofa_ablation.log 2>&1 || echo "FAILED sofa_ablation"
# ---- 6. aggregate + figure
step report; $P report.py > $L/report.log 2>&1 || echo "FAILED report"
$P fig_horizon_curves_framec.py > $L/fig_horizon.log 2>&1 || echo "FAILED fig_horizon"
echo "DOWNSTREAM CHAIN DONE $(date)"
