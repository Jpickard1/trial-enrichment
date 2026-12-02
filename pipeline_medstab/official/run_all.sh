#!/usr/bin/env bash
# The corrected cut at all three sites (every reported MEDS-Tab number), then, for information only, the old
# hour-bin cut at MGB for the comparison with the August predictions.  Each stage waits for load < LOAD_MAX.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$HERE/_env.sh"
bash "$HERE/run_cut.sh" floorhr medstab_official mgb mimic eicu > "$ROOT/run_floorhr.log" 2>&1 || { echo "FLOORHR FAILED $(date)"; exit 1; }
bash "$HERE/run_cut.sh" hourbin medstab_official_hourbin mgb > "$ROOT/run_hourbin.log" 2>&1 || echo "HOURBIN FAILED $(date)"
echo "RUN_ALL DONE $(date)"
