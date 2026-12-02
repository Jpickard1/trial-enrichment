#!/usr/bin/env bash
# Tuning sensitivity (information only, never a reported benchmark number): the package's Optuna sweep, N trials
# per organ and fold, corrected cut, MGB 24 h only -> preds/medstab_official_tuned<N>/mgb.parquet.
#   bash run_tuned.sh [N=10]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$HERE/_env.sh"; use_patched
N=${1:-10}; LOAD_MAX=${LOAD_MAX:-60}
while awk -v m="$LOAD_MAX" '{exit !($2 >= m)}' /proc/loadavg; do echo "[wait] load $(cut -d' ' -f1-3 /proc/loadavg) >= $LOAD_MAX ($(date +%H:%M))"; sleep 300; done
"$MT/python" "$HERE/fit.py" --cut floorhr --sites mgb --tasks resp_24h cardio_24h renal_24h liver_24h coag_24h cns_24h --n-trials "$N" --jobs 2 --root "$ROOT"
"$MT/python" "$HERE/collect.py" --cut floorhr --name "medstab_official_tuned$N" --sites mgb --root "$ROOT" --models "models_tuned$N"
echo "RUN_TUNED DONE $(date)"
