#!/usr/bin/env python
"""Stage 5a (MEDS-Tab, organ-failure benchmark): write the benchmark grid as MEDS-Tab/ACES label shards.

For one site, takes the SAMPLED rows of labels_wide.parquet (the shared prediction grid every model in
mgb_bench is scored on) and writes them as per-shard label parquets (subject_id, prediction_time,
boolean_value) under <view>/labels/<split>/<shard>.parquet, mirroring the layout ACES produces in
01_extract_labels.sh.  One label set serves all 12 organ-failure tasks: the 12 heads are fitted later on
the SAME feature rows (06_organ_failure_xgb.py), so boolean_value here is only a placeholder
(= any 6h/24h onset, never read downstream).

Rows are routed to the shard that holds the subject (MEDS shards are subject-disjoint) and sorted by
(subject_id, prediction_time) -- meds-tab's label-gated tabularization emits matrix row i for label row i
(join_asof on the label frame), so this order is what 06 re-derives when aligning to load_grid(site).

Grid rows come from --bench-root (default: $BENCH_ROOT, else the v2 benchmark root mgb_bench_v2).  Refuses to
write if <site_out_dir>/labels already exists, unless --force.

usage: python 05a_make_grid_labels.py <site> <site_out_dir> [--bench-root R] [--force]
       (shards at <site_out_dir>/meds/data/<split>/*.parquet)
"""
import argparse
import os
import sys
from pathlib import Path
import polars as pl

ap = argparse.ArgumentParser()
ap.add_argument("site"); ap.add_argument("view", type=Path)
ap.add_argument("--bench-root", type=Path, default=Path(os.environ.get("BENCH_ROOT", "/data/nguyenha/bfm/mgb_bench_v2")))
ap.add_argument("--force", action="store_true")
args = ap.parse_args()
site, view, bench_root = args.site, args.view, args.bench_root
if (view / "labels").exists() and not args.force:
    sys.exit(f"[05a] refusing to overwrite {view / 'labels'} (pass --force)")
grid = pl.read_parquet(bench_root / "labels" / site / "labels_wide.parquet").filter(pl.col("sampled"))
# BENCH_FLOOR_HOUR=1: cut at the last completed clock hour (see mgb_bench/probe_eval.load_grid).
# The MEDS stream stamps vitals, ventilation and medications at the start of their hour, so a
# window ending at t_k would otherwise include events up to 59 minutes after it.
if os.environ.get("BENCH_FLOOR_HOUR", "") == "1":
    grid = grid.with_columns(prediction_time=pl.col("prediction_time").dt.truncate("1h") - pl.duration(microseconds=1))
# BENCH_MEDS_SHIFT=1: the MGB MEDS view is shifted +100 years (common.MEDS_TIME_SHIFT_DAYS); the
# label times have to live in the same epoch or every window is empty.
if os.environ.get("BENCH_MEDS_SHIFT", "") == "1":
    grid = grid.with_columns(prediction_time=pl.col("prediction_time") + pl.duration(days={"mgb": 36525}.get(site, 0)))
ycols = [c for c in grid.columns if c.startswith("y_")]
lab = grid.select(
    "subject_id", "prediction_time",
    boolean_value=pl.max_horizontal([pl.col(c).fill_null(0) for c in ycols]).cast(pl.Boolean),
).sort("subject_id", "prediction_time")
assert not lab.select(pl.struct("subject_id", "prediction_time").is_duplicated().any()).item()

n_written, seen = 0, set()
for shard in sorted((view / "meds" / "data").glob("*/*.parquet")):
    subs = pl.scan_parquet(shard).select("subject_id").unique().collect()["subject_id"]
    part = lab.filter(pl.col("subject_id").is_in(subs))
    out = view / "labels" / shard.parent.name / shard.name
    out.parent.mkdir(parents=True, exist_ok=True)
    part.write_parquet(out)
    n_written += part.height; seen.update(part["subject_id"].to_list())
    print(f"[05a] {site} {shard.parent.name}/{shard.name}: {part.height} label rows ({part['subject_id'].n_unique()} subjects)")
print(f"[05a] {site}: {n_written}/{lab.height} grid rows routed to shards; subjects {len(seen)}/{lab['subject_id'].n_unique()}")
assert n_written == lab.height, "some grid subjects are missing from the MEDS shards"
