#!/usr/bin/env bash
# Build the patched copy of meds-tab 0.2.0 that every stage of this pipeline imports.
#   bash apply_patch.sh        -> $PATCHED/src/MEDS_tabular_automl  (stock 0.2.0 + the two meds_tab_0.2.0_*.patch files)
# The stock package is taken from a git checkout of the upstream repository at tag 0.2.0 (MEDSTAB_SRC); the
# installed (editable) package is not modified.  Stages put $PATCHED/src first on PYTHONPATH and check that
# the module they import comes from there (see _env.sh).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$HERE/_env.sh"
[[ "$(git -C "$MEDSTAB_SRC" describe --tags --exact-match 0.2.0^{commit} 2>/dev/null)" == "0.2.0" ]] || { echo "no tag 0.2.0 in $MEDSTAB_SRC"; exit 1; }
[[ "$(git -C "$MEDSTAB_SRC" rev-parse 0.2.0^{commit})" == "f506448"* ]] || { echo "tag 0.2.0 is not commit f506448"; exit 1; }
rm -rf "$PATCHED"; mkdir -p "$PATCHED"
git -C "$MEDSTAB_SRC" archive 0.2.0 src pyproject.toml | tar -x -C "$PATCHED"
patch -d "$PATCHED" -p1 < "$HERE/meds_tab_0.2.0_value_filter.patch"
patch -d "$PATCHED" -p1 < "$HERE/meds_tab_0.2.0_window_aggregation.patch"
PYTHONPATH="$PATCHED/src" "$MT/python" "$HERE/test_value_patch.py"
echo "PATCHED meds-tab 0.2.0 at $PATCHED"
