#!/usr/bin/env bash
# Draw every data figure of the manuscript from saved results.
#
#   bash scripts/make_paper_figures.sh [--lead-time] [OUT_DIR]        (default OUT_DIR: paper/figs)
#
# Fig. 1   fig1_overview                pipeline/fig_overview.py                            (schematic, no data)
# Fig. 2   discrimination_calibration   pipeline/fig_discrimination_calibration_framec.py   root F
# Fig. 3   lead_time                    pipeline/fig_lead_time_framec.py                    root F
# Fig. 4   cfm_benchmark                pipeline/fig_cfm_paired_framec.py                   root FM
# Fig. S1  suppfig_censoring            pipeline/fig_supplement.py censoring                results/ (this repo)
# Fig. S2  suppfig_thresholds           pipeline/fig_supplement.py thresholds               root F
# Fig. S3  suppfig_matched              pipeline/fig_supplement.py matched                  root F
# Fig. S4  suppfig_fm_benchmark         pipeline/fig_supplement.py fm_benchmark             results/ + GENHPF_METRICS
#
# The scripts read aggregate CSVs only; nothing is refitted, so a run takes about a minute.
# --lead-time first recomputes the two lead-time CSVs from the full-grid predictions
# (lead_time_framec.py, bootstrap; slower).
#
# Environment:
#   F               full-grid root                            default /data/nguyenha/bfm/mgb_bench_v2_full
#   FM              benchmark root with SimCLR GenHPF         default /data/nguyenha/bfm/mgb_bench_v2_simclr
#   GENHPF_METRICS  CSV with the SimCLR GenHPF metric rows    default $FM/results/fm_benchmark_mgb_trained_full_metrics.csv
#   PY              python of the `bench` env                 default /data/nguyenha/miniforge3/envs/bench/bin/python
set -euo pipefail

LEAD=0
if [[ "${1:-}" == "--lead-time" ]]; then LEAD=1; shift; fi
REPO=$(cd "$(dirname "$0")/.." && pwd)
F=${F:-/data/nguyenha/bfm/mgb_bench_v2_full}
FM=${FM:-/data/nguyenha/bfm/mgb_bench_v2_simclr}
GENHPF_METRICS=${GENHPF_METRICS:-$FM/results/fm_benchmark_mgb_trained_full_metrics.csv}
PY=${PY:-/data/nguyenha/miniforge3/envs/bench/bin/python}
OUT=$(mkdir -p "${1:-$REPO/paper/figs}" && cd "${1:-$REPO/paper/figs}" && pwd)
export PAPER_FIGS=$OUT PAPER_TABLES=$OUT/tables

need() { [[ -e "$1" ]] || { echo "missing input: $1" >&2; exit 1; }; }
for f in fm_benchmark_mgb_trained_full_metrics.csv calibration_framec_bins.csv enrichment_framec_v2.csv; do need "$F/results/$f"; done
need "$FM/results/paired_delta_auroc_framec_v2.csv"
need "$GENHPF_METRICS"
(( LEAD )) || for f in lead_time_auroc_by_lead.csv lead_time_matched_spec.csv; do need "$F/results/$f"; done

cd "$REPO/pipeline"
echo "commit $(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet HEAD -- . || echo ' (uncommitted changes)')"

if (( LEAD )); then
  echo "[lead time] recomputing results from full-grid predictions"
  BENCH_ROOT=$F "$PY" -B lead_time_framec.py
fi
echo "[Fig. 1]";      "$PY" -B fig_overview.py
echo "[Fig. 2]";      BENCH_ROOT=$F  "$PY" -B fig_discrimination_calibration_framec.py
echo "[Fig. 3]";      BENCH_ROOT=$F  "$PY" -B fig_lead_time_framec.py
echo "[Fig. 4]";      BENCH_ROOT=$FM "$PY" -B fig_cfm_paired_framec.py > /dev/null
echo "[Figs. S1-S4]"; BENCH_ROOT=$F  "$PY" -B fig_supplement.py --genhpf-metrics "$GENHPF_METRICS"

ls -l "$OUT"/*.pdf
