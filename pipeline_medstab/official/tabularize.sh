#!/usr/bin/env bash
# Official meds-tab tabularization (patched 0.2.0, apply_patch.sh) of one prepared view (prepare.py),
# label-gated on the benchmark grid rows.
#   bash tabularize.sh describe            code vocabulary: meds-tab-describe on the full MGB MEDS view (once)
#   bash tabularize.sh <cut> <site> [W]    meds-tab-tabularize-static, then -time-series with W worker processes
# Windows and aggregations (_env.sh) are those of the August benchmark run (the hydra overrides in its
# tabularization logs) and of pipeline_medstab/env.sh.  The vocabulary is MGB's for every site, so feature
# columns are identical across sites.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$HERE/_env.sh"; use_patched

if [[ "$1" == "describe" ]]; then
  mkdir -p "$ROOT/describe_mgb"
  "$MT/meds-tab-describe" "input_dir=$MGB_MEDS" "output_dir=$ROOT/describe_mgb" > "$ROOT/describe_mgb/describe.log" 2>&1
  echo "DESCRIBED $(date)"; exit 0
fi
CUT=$1; SITE=$2; W=${3:-2}; V=$ROOT/$CUT/$SITE
[[ -f "$ROOT/describe_mgb/metadata/codes.parquet" ]] || { echo "run: tabularize.sh describe"; exit 1; }
mkdir -p "$V/metadata"; cp -n "$ROOT/describe_mgb/metadata/codes.parquet" "$V/metadata/codes.parquet"
COMMON=("input_dir=$V/data" "output_dir=$V" do_overwrite=False "input_label_dir=$V/grid_labels" "$MINC" "$AGGS" "$WINDOWS")
"$MT/meds-tab-tabularize-static" "${COMMON[@]}" > "$V/static.log" 2>&1
for w in $(seq 0 $((W - 1))); do
  "$MT/meds-tab-tabularize-time-series" worker=$w "${COMMON[@]}" > "$V/worker_$w.log" 2>&1 &
done
wait; echo "TABULARIZED $CUT/$SITE $(date)"
