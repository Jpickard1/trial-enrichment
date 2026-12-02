#!/usr/bin/env bash
# One cut end to end, two processes at most, each stage started only when the 5-minute load is below LOAD_MAX:
#   bash run_cut.sh floorhr medstab_official mgb mimic eicu           the corrected cut, every reported number
#   bash run_cut.sh hourbin medstab_official_hourbin mgb              the old cut (information only: August comparison)
# Stages are restartable: finished matrices, caches and fits are skipped.  check_features.py gates the fits:
# if the matrices of any site disagree with the raw events, the run stops before a model is trained.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$HERE/_env.sh"; use_patched
CUT=$1; NAME=$2; shift 2; SITES=("$@"); LOAD_MAX=${LOAD_MAX:-60}
wait_load () { while awk -v m="$LOAD_MAX" '{exit !($2 >= m)}' /proc/loadavg; do echo "[wait] load $(cut -d' ' -f1-3 /proc/loadavg) >= $LOAD_MAX before: $1 ($(date +%H:%M))"; sleep 300; done; echo "[start] $1 at load $(cut -d' ' -f1-3 /proc/loadavg) $(date +%H:%M)"; }
[[ -f "$ROOT/describe_mgb/metadata/codes.parquet" ]] || { wait_load describe; bash "$HERE/tabularize.sh" describe; }
for s in "${SITES[@]}"; do
  [[ -f "$ROOT/$CUT/$s/grid_rows.parquet" ]] || POLARS_MAX_THREADS=4 "$MT/python" "$HERE/prepare.py" "$s" --cut "$CUT" --root "$ROOT"
  wait_load "tabularize $CUT/$s"; bash "$HERE/tabularize.sh" "$CUT" "$s" 2
  "$MT/python" "$HERE/check_features.py" --cut "$CUT" --site "$s" --root "$ROOT" --out "$ROOT/$CUT/$s/check_features.csv" --force | tee "$ROOT/$CUT/$s/check_features.log" | tail -4
  wait_load "cache_rows $CUT/$s"; "$MT/python" "$HERE/cache_rows.py" --cut "$CUT" --sites "$s" --root "$ROOT"
done
wait_load "fit $CUT"; "$MT/python" "$HERE/fit.py" --cut "$CUT" --sites "${SITES[@]}" --jobs 2 --root "$ROOT"
"$MT/python" "$HERE/collect.py" --cut "$CUT" --name "$NAME" --sites "${SITES[@]}" --root "$ROOT"
echo "RUN_CUT DONE $CUT $(date)"
