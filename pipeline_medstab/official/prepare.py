#!/usr/bin/env python
"""Inputs for the official meds-tab CLI on the benchmark grid: MEDS shards by PRISM fold, grid labels, task labels.

For one site and one cut, writes under <root>/<cut>/<site>/:
    data/<split>/<shard>.parquet           the harmonized MEDS events of the grid subjects, sorted by
                                           (subject_id, time).  External sites: one shard per PRISM fold,
                                           f<k>.  MGB: two per fold, f<k>a and f<k>s, where f<k>s holds a fixed
                                           random 10% of the fold's subjects (STOP_FRAC, STOP_SEED) reserved for
                                           early stopping and f<k>a the rest.  split is `train` at MGB and
                                           `held_out` externally; the roles a model run needs are assigned
                                           later by symlink (fit.py).
    grid_labels/<split>/<shard>.parquet    every sampled grid row of the shard (subject_id, prediction_time,
                                           boolean_value placeholder), the label set meds-tab tabularizes at:
                                           matrix row i is label row i.
    tasks/<organ>_<h>h/labels/<split>/<shard>.parquet
                                           the task's at-risk rows only, with boolean_value = the PRISM label
                                           and event_id = that row's index in grid_labels, which is how
                                           meds-tab's TabularDataset selects matrix rows for a task.
    grid_rows.parquet                      (stay_id, k, subject_id, prediction_time as in the benchmark, shard,
                                           event_id): the key back to the benchmark grid for collect.py.
Rows, labels, at-risk sets and folds are read from the benchmark and not changed.

--cut hourbin   label time = t_k.  The hour-binned MEDS stream stamps vitals, ventilation and medications at
                the START of their clock hour, so this admits events up to 59 min after t_k.  Kept only to
                validate this pipeline against the August predictions, which were made this way.
--cut floorhr   label time = the last completed clock hour before t_k (t_k floored to the hour, minus 1 us),
                the leak-free cut used for every reported number (as probe_eval.load_grid, BENCH_FLOOR_HOUR=1).
The MGB MEDS view is shifted by +36,525 days (mgb_bench/common.MEDS_TIME_SHIFT_DAYS); label times are moved
into the same epoch.

Grid rows and labels come from --bench-root (default: $BENCH_ROOT, else the v2 benchmark root mgb_bench_v2).
The MEDS events come from --meds-root (default: $MEDS_ROOT, else the frozen root's meds/): v2 regenerated the
labels only and has no MEDS view of its own.  Subject folds are `fold_bench` when the root has it (v2: the
frozen benchmark folds; v2's own `fold` differs), else `fold`.
Refuses to write into a view that already holds a prepared site (grid_rows.parquet or data/) unless --force.

Run (medstab env): python prepare.py <site> --cut floorhr [--root ...] [--bench-root ...] [--limit-subjects N] [--force]
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
import polars as pl

BENCH_ROOT = Path(os.environ.get("BENCH_ROOT", "/data/nguyenha/bfm/mgb_bench_v2"))
MEDS_ROOT = Path(os.environ.get("MEDS_ROOT", "/data/nguyenha/bfm/mgb_bench/meds"))
MEDS_SHIFT_DAYS = {"mgb": 36525, "mimic": 0, "eicu": 0}       # = mgb_bench/common.MEDS_TIME_SHIFT_DAYS
ORGANS = ("resp", "cardio", "renal", "liver", "coag", "cns")
HORIZONS = (6, 24)
N_FOLDS = 5
STOP_FRAC, STOP_SEED = 0.10, 20261007      # MGB: share of each fold's subjects set aside for early stopping


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("site", choices=sorted(MEDS_SHIFT_DAYS)); ap.add_argument("--cut", required=True, choices=["hourbin", "floorhr"])
    ap.add_argument("--root", type=Path, default=Path("/data/nguyenha/bfm/medstab_official"))
    ap.add_argument("--limit-subjects", type=int, default=0, help="smoke test: keep the first N grid subjects per fold")
    ap.add_argument("--bench-root", type=Path, default=BENCH_ROOT, help="benchmark root whose rows, labels and folds are used")
    ap.add_argument("--meds-root", type=Path, default=MEDS_ROOT, help="directory holding <site>/data/*/*.parquet")
    ap.add_argument("--force", action="store_true", help="overwrite an existing prepared view")
    a = ap.parse_args()
    view = a.root / a.cut / a.site
    split = "train" if a.site == "mgb" else "held_out"
    clash = [p for p in (view / "grid_rows.parquet", view / "data") if p.exists()]
    if clash and not a.force:
        sys.exit(f"[prepare] refusing to overwrite {', '.join(map(str, clash))} (pass --force or another --root)")

    grid = pl.read_parquet(a.bench_root / "labels" / a.site / "labels_wide.parquet").filter(pl.col("sampled"))
    if "fold_bench" in grid.columns:
        grid = grid.with_columns(fold=pl.col("fold_bench"))
    print(f"[prepare] {a.site}/{a.cut}: rows from {a.bench_root}, MEDS from {a.meds_root}", flush=True)
    assert grid.group_by("subject_id").agg(pl.col("fold").n_unique())["fold"].max() == 1
    if a.limit_subjects:
        keep = grid.select("subject_id", "fold").unique().sort("subject_id").group_by("fold", maintain_order=True).head(a.limit_subjects)
        grid = grid.filter(pl.col("subject_id").is_in(keep["subject_id"].implode()))
    t = pl.col("prediction_time")
    cut = t if a.cut == "hourbin" else t.dt.truncate("1h") - pl.duration(microseconds=1)
    grid = grid.with_columns(label_time=cut + pl.duration(days=MEDS_SHIFT_DAYS[a.site])).sort("subject_id", "label_time")
    assert not grid.select(pl.struct("subject_id", "label_time").is_duplicated().any()).item()
    if a.site == "mgb":      # subject-level, per fold, fixed seed: the stopping subjects of fold k never leave fold k
        subj = grid.select("subject_id", "fold").unique().sort("subject_id")
        stop = pl.concat([s.sample(n=max(1, round(STOP_FRAC * s.height)), seed=STOP_SEED + k, shuffle=False)
                          for (k,), s in sorted(subj.group_by("fold"), key=lambda x: x[0][0])])["subject_id"]
        part = pl.when(pl.col("subject_id").is_in(stop.implode())).then(pl.lit("s")).otherwise(pl.lit("a"))
    else:
        part = pl.lit("")
    grid = grid.with_columns(shard="f" + pl.col("fold").cast(pl.String) + part)
    grid = grid.with_columns(event_id=pl.int_range(pl.len()).over("shard").cast(pl.Int64))

    src = pl.scan_parquet(a.meds_root / a.site / "data" / "*" / "*.parquet").select("subject_id", "time", "code", "numeric_value")
    for k in sorted(grid["shard"].unique().to_list()):
        g = grid.filter(pl.col("shard") == k)
        subs = g["subject_id"].unique()
        out = view / "data" / split / f"{k}.parquet"; out.parent.mkdir(parents=True, exist_ok=True)
        ev = src.filter(pl.col("subject_id").is_in(subs.implode())).sort("subject_id", "time", nulls_last=False, maintain_order=True).collect()
        assert ev["subject_id"].n_unique() == subs.len(), "grid subjects missing from the MEDS view"
        ev.write_parquet(out)
        lab = view / "grid_labels" / split / f"{k}.parquet"; lab.parent.mkdir(parents=True, exist_ok=True)
        ycols = [c for c in g.columns if c.startswith("y_")]
        g.select("subject_id", prediction_time="label_time",
                 boolean_value=pl.max_horizontal([pl.col(c).fill_null(0) for c in ycols]).cast(pl.Boolean)).write_parquet(lab)
        for organ in ORGANS:
            for h in HORIZONS:
                y = f"y_{organ}_{h}h"
                tl = view / "tasks" / f"{organ}_{h}h" / "labels" / split / f"{k}.parquet"; tl.parent.mkdir(parents=True, exist_ok=True)
                (g.filter(pl.col(y).is_not_null())
                  .select("subject_id", prediction_time="label_time", boolean_value=pl.col(y).cast(pl.Boolean), event_id="event_id").write_parquet(tl))
        print(f"[prepare] {a.site}/{a.cut} {k}: {subs.len()} subjects, {ev.height} events, {g.height} grid rows", flush=True)
    grid.select("stay_id", "k", "subject_id", "prediction_time", "label_time", "shard", "event_id").write_parquet(view / "grid_rows.parquet")
    print(f"[prepare] {a.site}/{a.cut}: {grid.height} grid rows -> {view}")


if __name__ == "__main__":
    main()
