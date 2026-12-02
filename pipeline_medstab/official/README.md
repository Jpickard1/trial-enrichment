# pipeline_medstab_official: the benchmark's MEDS-Tab row on the official package

Replaces, for every reported number, the two pieces of the August MEDS-Tab row that survive only as
reconstructions: `pipeline_medstab/05_tabularize_harmonized.sh` (lost; rebuilt from hydra logs as
`mgb_bench/jobs/floorhour_medstab.sh`) and `pipeline_medstab/06_organ_failure_xgb.py` (bytecode only).
Those are SUPERSEDED and must not be used for a reported number.

| File | Stage |
|---|---|
| `requirements.txt` | `meds-tab==0.2.0` and the resolved versions of the `medstab` env (Python 3.12) |
| `prepare.py` | harmonized MEDS shards by PRISM fold, grid labels (cut `hourbin` or `floorhr`), per-task label files |
| `tabularize.sh` | `meds-tab-describe` (MGB vocabulary), `meds-tab-tabularize-static`, `meds-tab-tabularize-time-series` |
| `collect.py` | predictions back onto the benchmark grid as `BENCH_ROOT/preds/<name>/<site>.parquet` |

## Patches to meds-tab 0.2.0 (pinned; `apply_patch.sh`)

The released package's numeric-value path does not produce what it documents. Stock 0.2.0 is exported from tag
`0.2.0` (commit f506448) and patched into `$ROOT/meds_tab_0.2.0_patched`; the installed package is untouched and
every stage refuses to run unless it imports the patched copy with **scipy 1.18.0 and xgboost 3.3.0** (`_env.sh`;
the patches were written and tested against exactly these, see `requirements.txt`).

| Patch | Defect in stock 0.2.0 | Effect |
|---|---|---|
| `meds_tab_0.2.0_value_filter.patch` | `get_long_value_df` filters raw codes against feature names | every `value/*` matrix empty |
| `meds_tab_0.2.0_window_aggregation.patch` (1) | sparse min/max result written to row 0 of the matrix; absent measurements counted as 0 | min / max unusable |
| (2) | rows sharing a timestamp merged with an exclusive slice | last event row of every timestamp lost, single-row timestamps lost entirely |
| (3) | label-gated window taken around the subject's last event, `(e - w, e]` | not the window before the prediction time `(T - w, T]` |
| (4) | second pass re-applies `count` and `sum_sqd` to per-timestamp results | counts timestamps, sums fourth powers |

`test_value_patch.py`: five tests, all fail on stock 0.2.0, all pass patched. `UPSTREAM_ISSUE.md`: draft for upstream.
Known and unchanged: the matrices are sparse, so a measured value of exactly 0 is indistinguishable from "not
measured" (it counts toward `count` and `sum` but not toward `min` / `max`).

`check_features.py` recomputes count / sum / min / max of 10 lab and vital codes for ~100 sampled (grid row, window)
pairs straight from the MEDS events, without meds-tab, and must agree with the matrices in every comparison;
`run_cut.sh` runs it after each tabularization and stops before any model is fitted if it fails.

## Protocol

Fixed default XGBoost configuration, no search (`fit.py` docstring lists it). MGB out-of-fold on PRISM's folds; the
early-stopping set is a fixed random 10% of the outer-training subjects (`prepare.py`: `STOP_FRAC`, `STOP_SEED`),
so a model trains on 72% of MGB subjects; `fit.check_roles` asserts train, stopping and test subjects are disjoint.
External sites: fitted on 90% of MGB, stopped on the other 10%.

| File | Stage |
|---|---|
| `check_features.py` | independent feature check (gate) |
| `cache_rows.py` | per-task row cut of the grid-gated matrices (package's `generate_row_cached_matrix`) |
| `fit.py` | `meds-tab-xgboost`, one run per site, task and fold |
| `run_cut.sh`, `run_all.sh` | one cut end to end; the corrected cut then the hour-bin comparison, load-gated |

## STATUS (2026-10-07 night)

Smoke-tested end to end (200 MGB + 75 MIMIC-IV subjects): tests pass, `check_features.py` PASS (4,080 of 4,080
comparisons, two seeds), fits and collection run under the new fold protocol. Full runs launched by `run_all.sh`;
see `paper/todo_report.md` for their state. Earlier notes below are superseded where they disagree.

### Earlier notes (2026-10-07 evening)


Smoke test (60 MGB subjects per fold, `hourbin`): `prepare.py` and `tabularize.sh` run end to end, including the
static step. Two things stop it there:

1. **meds-tab 0.2.0 writes no numeric-value features.** `generate_ts_features.get_long_value_df` filters
   `pl.col("code").is_in(ts_columns)`, where `ts_columns` are feature names (`LAB//creatinine/value`) and
   `code` is the raw code (`LAB//creatinine`), so nothing matches and every `value/{count,sum,sum_sqd,min,max}`
   matrix is empty (shape n x 42, 0 stored values). Reproduced on a 3-row synthetic frame. The clone is the
   pristine 0.2.0 tag (commit f506448; bytecode headers match the sources) and `origin/main` has no later
   change to that file. Code-count and static features are written normally.
   The August matrices (`medstab_data/mgb_bench/mgb/tabularize`, 2026-08-22) DO hold values (341,432 in
   `train/0/1d/value/max`), so the lost script worked around this in a way its hydra logs do not record.
   The reconstructed run of 2026-10-07 (`medstab_data/floorhr/`) has empty value matrices too.
2. **`sweep.py` as written fails** (`Invalid size for label`): `meds-tab-xgboost` does not subset matrix rows
   by `event_id`; it expects matrices already cut to the task's rows. `meds-tab-cache-task` does that cut, but
   it indexes an un-gated tabularization (one row per event time), not one gated on the grid rows. Fix, once
   (1) is decided: cut the gated matrices per task with the package's own
   `scripts.cache_task.generate_row_cached_matrix`, using the `event_id` already written by `prepare.py`.

Planned protocol (unchanged by the above): MGB out-of-fold, held_out = fold k, tuning = fold k+1, train = the
other three; external sites scored by a model trained on MGB folds 0-3 and tuned on fold 4.
