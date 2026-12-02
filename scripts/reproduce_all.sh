#!/usr/bin/env bash
# Regenerate every table and reported number of the manuscript from the two data roots, in the order of
# a6eb0e7 ("Step 1: regenerate numbers.tex, tables and figures from the v2 roots").
#
#   bash scripts/reproduce_all.sh [--from STEP] F V OUT
#     F    full-grid view root   (/data/nguyenha/bfm/mgb_bench_v2_full on the original machine)
#     V    benchmark root        (/data/nguyenha/bfm/mgb_bench_v2)
#     OUT  a new directory; every output goes under it
#     --from STEP  resume a stopped run in its OUT at STEP (one of $STEPS below), skipping the steps
#                  before it.  F and V must be the run's; the checkout must be clean, and may differ from
#                  the commit the run started at only in this script and REPRODUCE.md.
#
# F and V are read-only inputs.  OUT/F and OUT/V are shadow roots: the inputs (features, labels, SOFA,
# embeddings, the predictions no stage rewrites) are symlinks into F and V; results/ is a copy (the
# analyses of chains A, B and D that no stage below reruns are read from it); logs and the predictions
# the stages refit are new.  The stages run in a private mount namespace in which F, V, the frozen root
# they link to and this checkout are mounted read-only, so a write outside OUT fails instead of
# overwriting shared data.  Outputs:
#   OUT/F, OUT/V                 results/, preds/ and logs of every stage
#   OUT/PRISM_FIXES_RESULTS      the CSVs numbers.tex reads
#   OUT/paper                    numbers.tex, tables/, figs/
#   OUT/reproduce_all.log        stage timings; OUT/not_rewritten.txt lists the copied results no stage rewrote
#   OUT/trace/strace_*.log       every exec, fork, file open and rename of the stages (strace, one log per invocation)
#   OUT/paper_inputs.txt         what the paper generators read; OUT/stale_reads.txt, copied results other steps read
#
# The run fails at the end unless every file the paper build read inside OUT was written by this run before
# it was read (scripts/check_paper_inputs.py; copies are traced to their source).  results/per_model is not
# copied, so report.py recomputes every model's metrics from its predictions.
#
# Starts from fitted models and predictions, not from raw data: the features, labels and PRISM boosters
# (jobs/fixes3_fullview.sh, jobs/fixes3_benchmark.sh, run_prism.py --full), the foundation-model probes
# (jobs/fixes3_benchmark_extras.sh) and the Delphi-2M embedding must already be in F and V.  REPRODUCE.md
# lists them.  The job scripts keep going after a failed step and print "FAILED ..."; this script stops.
set -euo pipefail

usage() { echo "usage: bash scripts/reproduce_all.sh F V OUT" >&2; exit 2; }
say() { echo "[$(date '+%F %H:%M:%S')] $*"; }
die() { echo "reproduce_all: $*" >&2; exit 1; }
REPO=$(cd "$(dirname "$0")/.." && pwd); BENCH=$REPO/pipeline
PY=${PY:-/data/nguyenha/miniforge3/envs/bench/bin/python}
# predictions the stages below refit; every other prediction directory is linked read-only
REFIT_F="lab_baseline prism_no_position prism_ablation_no_sofa prism_ablation_sofa_only"
REFIT_V="delphi prism_features_lgbm prism_features_lgbm_unshifted"
STEPS="sepsis_rows label_sensitivity downstream store231 store231u store231_metrics medstab_metrics delphi finish
       cohort_data_sources all_icu_metrics paired_fullgrid paired_hourleak casemix_bench hour_leak_audit renal
       store231_lastvalue_audit report_tables tables demographics numbers"

# ============================================================== stages (inside the namespace)
stages() {
  local F=$OUT/F V=$OUT/V
  export F V PY PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
  export PAPER_FIGS=$OUT/paper/figs PRISM_FIXES_RESULTS=$OUT/PRISM_FIXES_RESULTS PAPER=$OUT/paper
  cd "$REPO"

  # Steps before $FROM are skipped; the first step that matches clears FROM.
  want() { if [ -n "$FROM" ] && [ "$1" != "$FROM" ]; then say "skip $1 (--from $FROM)"; return 1; fi; FROM=; }
  # Remove the copy of a result file that shadow() took from F or V, so the step that writes it starts from
  # nothing.  A file newer than .start was written by an earlier step of this run: stop instead.
  unshadow() {
    local f
    for f in "$@"; do
      [ -e "$f" ] || continue
      [ "$f" -nt "$OUT/.start" ] && die "$f was already written in this run by an earlier step"
      rm "$f"
    done
  }
  # A job script's log must end with its DONE line and contain no FAILED line.
  job() {
    local script=$1 log=$2 marker=$3
    say "$script -> $log"
    bash "$BENCH/jobs/$script" > "$log" 2>&1 || die "$script exited non-zero; see $log"
    ! grep -n "FAILED\|DID NOT FINISH" "$log" || die "$script reported a failed step; see $log"
    grep -q "$marker" "$log" || die "$script did not reach '$marker'; see $log"
  }
  # A single analysis, run from the benchmark directory; output goes to a log under the root's logs/.
  run() {
    local root=$1 tag=$2; shift 2
    say "$tag"
    (cd "$BENCH" && BENCH_ROOT="$root" nice -n 19 "$PY" -B "$@") > "$root/logs/repro_$tag.log" 2>&1 \
      || die "$tag failed; see $root/logs/repro_$tag.log"
  }

  # ---- 0. chain A's analyses on current code (the sepsis_rows and label_sensitivity steps of jobs/fixes3_fullview.sh,
  #         run here one by one): suspected-infection rows on F and V, then the label-sensitivity analyses
  #         C1-C7 on F (before chain C, which removes F/preds/prism_allrows)
  if want sepsis_rows; then
    unshadow "$F/results/sepsis_primary/row_counts.csv" "$V/results/sepsis_primary/row_counts.csv"
    POLARS_MAX_THREADS=16 run "$F" sepsis_rows sepsis_rows.py
    POLARS_MAX_THREADS=16 run "$V" sepsis_rows_retained sepsis_rows.py
  fi
  if want label_sensitivity; then
    unshadow "$F"/results/label_sensitivity/*.csv
    POLARS_MAX_THREADS=4 LS_CHUNK=20 run "$F" label_sensitivity label_sensitivity.py --jobs 16
  fi
  # ---- 1. chain C: every downstream analysis on the full grid, and figs 2-4 (root F)
  if want downstream; then job fixes3_downstream.sh "$V/fixes3_downstream.log" "DOWNSTREAM CHAIN DONE"; fi
  # ---- 1b. per-model metrics that the benchmark aggregate (report.py, step 2) reads: the 231-feature store
  #          refitted on the v2 benchmark rows, aligned and look-ahead joins (Table VI, 03be9de), and MEDS-Tab
  if want store231; then OMP_NUM_THREADS=16 BENCH_HORIZONS=6,24 run "$V" store231 run_prism_features_lgbm.py; fi
  if want store231u; then OMP_NUM_THREADS=16 BENCH_HORIZONS=6,24 run "$V" store231u run_prism_features_lgbm_unshifted.py; fi
  if want store231_metrics; then
    for s in mgb mimic eicu; do run "$V" "store231_metrics_$s" metrics.py prism_features_lgbm "$s"; done
    run "$V" store231u_metrics_mgb metrics.py prism_features_lgbm_unshifted mgb
  fi
  if want medstab_metrics; then for s in mgb mimic eicu; do run "$V" "medstab_metrics_$s" metrics.py medstab_official "$s"; done; fi
  # ---- 2. benchmark side with Delphi-2M: scores, paired deltas, token density, fig 5 (root V)
  if want delphi; then job fixes4_delphi.sh "$V/fixes4_delphi.log" "DELPHI CHAIN DONE"; fi
  # ---- 3. last chain: single-measure pairs on F, cohort table on V
  if want finish; then job fixes3_finish.sh "$V/fixes3_finish.log" "FINISH CHAIN DONE"; fi

  # ---- 4. analyses run by hand on 2026-10-13/15 and recorded only in commit messages or result files
  export POLARS_MAX_THREADS=8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  if want cohort_data_sources; then run "$F" cohort_data_sources cohort_data_sources.py --force; fi   # a6eb0e7
  # all_icu_secondary/metrics.csv (Oct 13 22:21; no recorded command): prism, 72 tasks, and lab_baseline, 12
  # tasks, per site.  cohort_metrics.py keeps the rows of models it is not asked for, so the copy goes first.
  if want all_icu_metrics; then unshadow "$F/results/all_icu_secondary/metrics.csv"
    run "$F" all_icu_metrics cohort_metrics.py --cohort all_icu --models prism lab_baseline --jobs 16; fi
  # paired_delta_auroc_framec.py --families refuses to overwrite; these two steps are the only writers of
  # their files, so the copies in OUT/V/results are removed first
  if want paired_fullgrid; then unshadow "$V/results/paired_delta_auroc_framec_fullgrid.csv"
    BENCH_HORIZONS=6,24 run "$V" paired_fullgrid paired_delta_auroc_framec.py --families fullgrid --jobs 16; fi   # a0ab5d9
  if want paired_hourleak; then unshadow "$V/results/paired_delta_auroc_framec_hourleak.csv"
    BENCH_HORIZONS=6,24 run "$V" paired_hourleak paired_delta_auroc_framec.py --families hourleak --jobs 16; fi   # a6eb0e7
  if want casemix_bench; then run "$V" casemix_bench framec_supp_analyses.py casemix; fi            # 642924f
  # the uncorrected cut, so BENCH_FLOOR_HOUR must be unset (ba7cdf5, c119a64)
  if want hour_leak_audit; then unshadow "$V/results/hour_leak_audit.csv"
    (unset BENCH_FLOOR_HOUR; run "$V" hour_leak_audit hour_leak_audit.py); fi
  # renal 6 h positive rate under the pre-fix urine rules (4be3abf); checks the rule against the frozen archive
  if want renal; then unshadow "$V/results/renal_before_after.csv"
    run "$V" renal renal_urine_before.py mgb --check-archive "$(dirname "$V_IN")/mgb_bench"; fi
  if want store231_lastvalue_audit; then run "$V" store231_lastvalue_audit store231_lastvalue_audit.py --force; fi   # 03be9de

  # ---- 5. the result CSVs that numbers.tex reads, into OUT/PRISM_FIXES_RESULTS
  if want report_tables; then
  say "prism_fixes3_report_tables.py"
  "$PY" -B scripts/prism_fixes3_report_tables.py "$V" "$F" > "$V/logs/repro_report_tables.log" 2>&1 \
    || die "prism_fixes3_report_tables.py failed; see $V/logs/repro_report_tables.log"
  # Seven inputs of numbers.tex that the report script does not copy (they were copied by hand)
  local R=$PRISM_FIXES_RESULTS
  cp "$V/results/paired_delta_auroc_framec_fullgrid.csv" "$R/fixes3_benchmark_paired_fullgrid.csv"
  cp "$V/results/paired_delta_auroc_framec_hourleak.csv" "$R/fixes3_benchmark_paired_hourleak.csv"
  cp "$V/results/casemix_framec.csv" "$R/fixes3_casemix_bench.csv"
  cp "$F/results/cohort_data_sources.csv" "$R/fixes3_cohort_data_sources.csv"
  cp "$V/results/store231_lastvalue_audit.csv" "$R/fixes3_store231_lastvalue_audit.csv"
  cp "$V/results/renal_before_after.csv" "$R/renal_before_after.csv"
  # The committed file holds the same 48 rows as these four files, in another row order.
  "$PY" -B -c 'import sys, pandas as pd; pd.concat([pd.read_csv(f) for f in sys.argv[2:]]).to_csv(sys.argv[1], index=False)' \
    "$R/fixes3_store231_metrics.csv" "$V"/results/per_model/prism_features_lgbm__{mgb,mimic,eicu}.csv \
    "$V/results/per_model/prism_features_lgbm_unshifted__mgb.csv"
  fi

  # ---- 6. tables, numbers
  if want tables; then say "make_tables_framec.py"
    "$PY" -B scripts/make_tables_framec.py --bench-root "$F" --fm-root "$V" --legacy-root "$V" --out "$PAPER/tables"; fi
  if want demographics; then say "make_table_demographics.py (Table S2; supplement.tex does not input it yet)"
    "$PY" -B scripts/make_table_demographics.py --bench-root "$F" --out "$PAPER/tables"; fi
  if want numbers; then say "make_numbers_tex.py"
    "$PY" -B scripts/make_numbers_tex.py --out "$PAPER/numbers.tex"; fi
}

if [ "${1:-}" = "--stages" ]; then           # re-entry inside the namespace
  OUT=$2 FROM=${3:-} V_IN=$4; stages; exit 0
fi

# ============================================================== preflight (outside)
FROM=
if [ "${1:-}" = "--from" ]; then
  FROM=${2:-}; shift 2 || usage
  [[ " $(echo $STEPS) " == *" $FROM "* ]] || die "unknown step '$FROM'; steps: $(echo $STEPS)"
fi
[ $# -eq 3 ] || usage
F=$(cd "$1" && pwd -P); V=$(cd "$2" && pwd -P)
if [ -z "$FROM" ]; then [ ! -e "$3" ] || die "$3 exists; OUT must be a new directory"
else [ -e "$3/.start" ] && [ -s "$3/reproduce_all.log" ] || die "--from: $3 is not the OUT of a started run"; fi
cd "$REPO"
[ -z "$(git status --porcelain)" ] || { git status --short >&2; die "working tree is dirty; commit or stash first"; }
HEAD0=$(git rev-parse HEAD)
[ -x "$PY" ] || die "python not found: $PY (set PY=...)"
command -v unshare > /dev/null || die "unshare (util-linux) not found"
strace --seccomp-bpf -f -qq -e trace=openat -o /dev/null true 2> /dev/null || die "strace with --seccomp-bpf (>= 5.3) not found"
grep -q "FULLVIEW CHAIN DONE" "$V/fixes3_fullview.log" 2>/dev/null || die "chain A (jobs/fixes3_fullview.sh) has not finished in $V"
grep -q "EXTRAS CHAIN DONE" "$V/fixes3_extras.log" 2>/dev/null || die "chain D (jobs/fixes3_benchmark_extras.sh) has not finished in $V"
[ -e "$V/embeddings/delphi/mgb.npz" ] || die "no MGB Delphi-2M embedding in $V (needed by fixes4_delphi.sh)"
[ -e "$REPO/models/prism_mgb_framec_full/lgbm_resp_6h.json" ] || die "models/prism_mgb_framec_full/lgbm_*.json (booster manifests) missing"
mkdir -p "$3"; OUT=$(cd "$3" && pwd -P)
case "$OUT/" in "$F"/*|"$V"/*|"$REPO"/*) die "OUT must not be inside F, V or the checkout";; esac

# ---- resume: same F and V as the run, and no change since its commit outside this script and REPRODUCE.md
if [ -n "$FROM" ]; then
  first=$(head -1 "$OUT/reproduce_all.log")
  C0=$(sed -n 's/.* commit \([0-9a-f]\{40\}\) .*/\1/p' <<< "$first")
  [ -n "$C0" ] || die "--from: no commit in the first line of $OUT/reproduce_all.log"
  [[ "$first" == *"  F=$F  V=$V  OUT=$OUT"* ]] || die "--from: F, V or OUT differ from the run's: $first"
  changed=$(git diff --name-only "$C0" HEAD | grep -vx "scripts/reproduce_all.sh\|scripts/check_paper_inputs.py\|REPRODUCE.md" || true)
  [ -z "$changed" ] || die "--from: files changed since the run's commit $C0: $(echo $changed)"
  say "resumed --from $FROM at commit $HEAD0 (run started at commit $C0; changed since: $(git diff --name-only "$C0" HEAD | tr '\n' ' '))" \
    | tee -a "$OUT/reproduce_all.log"
else

# ---- shadow roots: link inputs, copy results, fresh logs and refitted predictions
shadow() {
  local src=$1 dst=$2 refit=$3 e name
  mkdir -p "$dst/logs" "$dst/preds"
  for e in "$src"/*; do
    name=$(basename "$e")
    case "$name" in
      logs) ;;
      results) cp -a "$e" "$dst/results"            # per_model/ is recomputed from the predictions (report.py)
               rm -rf "$dst/results/per_model"; mkdir "$dst/results/per_model" ;;
      sepsis) for d in "$e"/*; do                   # rows.parquet is rewritten (sepsis_rows.py); the rest is linked
                mkdir -p "$dst/sepsis/$(basename "$d")"
                for x in "$d"/*; do [ "$(basename "$x")" = rows.parquet ] || ln -s "$(readlink -f "$x")" "$dst/sepsis/$(basename "$d")/"; done
              done ;;
      preds) for p in "$e"/*; do
               if [[ " $refit " == *" $(basename "$p") "* ]]; then mkdir "$dst/preds/$(basename "$p")"
               else ln -s "$(readlink -f "$p")" "$dst/preds/$(basename "$p")"; fi
             done ;;
      *.log) ;;                                  # job logs are written afresh under OUT
      *) ln -s "$(readlink -f "$e")" "$dst/$name" ;;
    esac
  done
}
shadow "$F" "$OUT/F" "$REFIT_F"
shadow "$V" "$OUT/V" "$REFIT_V"
# label_sensitivity.py reads F/preds/prism_allrows, which chain C removed from F after chain A
[ -e "$OUT/F/preds/prism_allrows" ] || ln -s "$(readlink -f "$V/preds/prism_full_allrows")" "$OUT/F/preds/prism_allrows"
cp -p "$V/fixes3_fullview.log" "$V/fixes3_extras.log" "$OUT/V/"   # the job scripts wait on these markers
mkdir -p "$OUT/PRISM_FIXES_RESULTS" "$OUT/paper/tables" "$OUT/paper/figs" "$OUT/trace"
touch "$OUT/.start"
fi

# Read-only: F, V, every root their symlinks lead to (V links into the frozen root), this checkout and
# the main checkout ~/MGB-main, which older scripts name.
ro_dirs() {
  local base t r; base=$(dirname "$F")
  echo "$F"; echo "$V"; echo "$REPO"
  if [ -d "$HOME/MGB-main" ]; then (cd "$HOME/MGB-main" && pwd -P); fi
  find "$F" "$V" -maxdepth 3 -type l -exec readlink -f {} \; | while read -r t; do
    case "$t" in
      "$F"/*|"$V"/*) ;;
      "$base"/*) r=${t#"$base"/}; echo "$base/${r%%/*}" ;;
      *) if [ -d "$t" ]; then echo "$t"; else dirname "$t"; fi ;;
    esac
  done
}
RO=$(ro_dirs | sort -u)
[ -n "$FROM" ] || say "commit $HEAD0  F=$F  V=$V  OUT=$OUT" | tee "$OUT/reproduce_all.log"
printf 'read-only: %s\n' $RO | tee -a "$OUT/reproduce_all.log"

# shellcheck disable=SC2016
unshare --user --map-root-user --mount bash -c '
  set -euo pipefail; out=$1 from=$2 v=$3; shift 3
  for d in "$@"; do mount --bind "$d" "$d"; mount -o remount,bind,ro "$d"; done
  ! touch "$1/.reproduce_all_rw_test" 2> /dev/null || { echo "read-only mount failed for $1" >&2; exit 1; }
  exec strace -f --seccomp-bpf -ttt -qq -s 4096 -e trace=execve,clone,clone3,fork,vfork,open,openat,rename,renameat,renameat2 \
    -o "$out/trace/strace_$(date +%Y%m%d_%H%M%S).log" bash "$0" --stages "$out" "$from" "$v"' "$REPO/scripts/reproduce_all.sh" "$OUT" "$FROM" "$V" $RO 2>&1 | tee -a "$OUT/reproduce_all.log"

# ---- after: results copied from F and V that no stage rewrote, and the checkout is still clean
find "$OUT/F/results" "$OUT/V/results" -type f ! -newer "$OUT/.start" | sed "s|^$OUT/||" | sort > "$OUT/not_rewritten.txt"
say "$(wc -l < "$OUT/not_rewritten.txt") copied result files were not rewritten (OUT/not_rewritten.txt)" | tee -a "$OUT/reproduce_all.log"
[ -z "$(git status --porcelain)" ] && [ "$(git rev-parse HEAD)" = "$HEAD0" ] || die "the checkout changed during the run"
"$PY" -B scripts/check_paper_inputs.py "$OUT" "$REPO" 2>&1 | tee -a "$OUT/reproduce_all.log" \
  || die "the paper build read files this run did not write first; see $OUT/paper_inputs.txt"
say "done: $OUT/paper" | tee -a "$OUT/reproduce_all.log"
