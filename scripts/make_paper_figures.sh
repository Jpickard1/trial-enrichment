#!/usr/bin/env bash
# Redraw every data figure of the PRISM manuscript from saved results.
#
#   bash scripts/make_paper_figures.sh [--lead-time] OUT_DIR
#
# Fig. 2  discrimination_calibration.{pdf,png}  fig_discrimination_calibration_framec.py  root F
# Fig. 3  lead_time.{pdf,png}                   fig_lead_time_framec.py                   root F
# Fig. 4  cfm_benchmark.{pdf,png}               fig_cfm_paired_framec.py                  root FM
# Fig. 1 (fig1_v1.png) is a hand-drawn schematic and is not generated.
#
# The figures only read CSVs under <root>/results/; nothing is refitted, so a run takes about a
# minute. --lead-time first recomputes the two lead-time CSVs from the full-grid predictions
# (lead_time_framec.py, bootstrap; slower).
#
# Roots (override through the environment):
#   F  full-grid root                       default /data/nguyenha/bfm/mgb_bench_v2_full
#   FM benchmark root with SimCLR GenHPF    default /data/nguyenha/bfm/mgb_bench_v2_simclr
#   PY python of the `bench` env            default /data/nguyenha/miniforge3/envs/bench/bin/python
set -euo pipefail

LEAD=0
if [[ "${1:-}" == "--lead-time" ]]; then LEAD=1; shift; fi
[[ $# -eq 1 ]] || { echo "usage: $0 [--lead-time] OUT_DIR" >&2; exit 2; }

REPO=$(cd "$(dirname "$0")/.." && pwd)
F=${F:-/data/nguyenha/bfm/mgb_bench_v2_full}
FM=${FM:-/data/nguyenha/bfm/mgb_bench_v2_simclr}
PY=${PY:-/data/nguyenha/miniforge3/envs/bench/bin/python}
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
export PAPER_FIGS=$OUT PAPER_TABLES=$OUT/tables

need() { [[ -e "$1" ]] || { echo "missing input: $1" >&2; exit 1; }; }
for f in fm_benchmark_mgb_trained_full_metrics.csv calibration_framec_bins.csv; do need "$F/results/$f"; done
need "$FM/results/paired_delta_auroc_framec_v2.csv"
(( LEAD )) || for f in lead_time_auroc_by_lead.csv lead_time_matched_spec.csv; do need "$F/results/$f"; done

cd "$REPO/pipeline"
echo "commit $(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet HEAD -- . || echo ' (uncommitted changes)')"

if (( LEAD )); then
  echo "[lead time] recomputing results from full-grid predictions"
  BENCH_ROOT=$F "$PY" -B lead_time_framec.py
fi
echo "[Fig. 2] discrimination and calibration";  BENCH_ROOT=$F  "$PY" -B fig_discrimination_calibration_framec.py
echo "[Fig. 3] lead time";                        BENCH_ROOT=$F  "$PY" -B fig_lead_time_framec.py
echo "[Fig. 4] foundation-model comparison";      BENCH_ROOT=$FM "$PY" -B fig_cfm_paired_framec.py

ls -l "$OUT"/*.pdf
