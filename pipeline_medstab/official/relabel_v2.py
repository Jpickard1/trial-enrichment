#!/usr/bin/env python
"""Re-point the tabularized MEDS-Tab inputs at the labels of a regenerated benchmark root.

The regenerated root (mgb_bench_v2) changes the RESPIRATORY label and at-risk set only, and its
benchmark rows are a subset of the frozen root's (restrict_benchmark_to_retained.py), on the same
subject folds.  The MEDS shards, the grid-gated matrices and the row index (`event_id`) therefore
stay valid; only the per-task label files and row caches of tasks whose labels changed must be
rebuilt.  This writes a new pipeline root next to the old one:

  <new>/<cut>/<site>/{data,metadata,tabularize,grid_labels,grid_rows.parquet}  -> symlinks to <old>
  <new>/<cut>/<site>/tasks/<task>     -> symlink to <old> when every label of the task on the benchmark
                                         rows is unchanged and no labelled MGB row was dropped;
                                         otherwise labels/<split>/<shard>.parquet are rewritten from
                                         the new root (cache_rows.py then cuts the matrices again)
External rows that left the benchmark (e.g. eICU-CRD patients under 18) stay in a symlinked task's
label files; they are scored and then dropped by collect.py --bench-root.

Run (any env with polars): python relabel_v2.py --cut floorhr --bench-root /data/nguyenha/bfm/mgb_bench_v2 \
        --old /data/nguyenha/bfm/medstab_official --new /data/nguyenha/bfm/medstab_official_v2
"""
from __future__ import annotations
import argparse
from pathlib import Path
import polars as pl

ORGANS = ("resp", "cardio", "renal", "liver", "coag", "cns")
TASKS = [f"{o}_{h}h" for h in (6, 24) for o in ORGANS]
SITES = ("mgb", "mimic", "eicu")


def link(dst: Path, src: Path) -> None:
    assert src.exists(), src
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", required=True); ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--old", type=Path, required=True); ap.add_argument("--new", type=Path, required=True)
    a = ap.parse_args()
    link(a.new / "meds_tab_0.2.0_patched", a.old / "meds_tab_0.2.0_patched")
    changed = set()
    frames = {}
    for site in SITES:
        o, n = a.old / a.cut / site, a.new / a.cut / site
        for d in ("data", "tabularize", "grid_labels", "grid_rows.parquet") + (("metadata",) if site == "mgb" else ()):
            link(n / d, o / d)
        rows = pl.read_parquet(o / "grid_rows.parquet")
        grid = pl.read_parquet(a.bench_root / "labels" / site / "labels_wide.parquet").filter(pl.col("sampled"))
        g = rows.join(grid.select(["stay_id", "k", "fold_bench"] + [f"y_{t}" for t in TASKS]), on=["stay_id", "k"], how="inner")
        assert g.height == grid.height, f"{site}: {grid.height - g.height} benchmark rows have no tabularized row"
        if site == "mgb":
            assert (g["shard"].str.slice(1, 1).cast(pl.Int64) == g["fold_bench"]).all(), "shards are not on the benchmark folds"
        frames[site] = (rows, g)
        split = "train" if site == "mgb" else "held_out"
        for task in TASKS:
            old = pl.concat([pl.read_parquet(f).with_columns(shard=pl.lit(f.stem)) for f in sorted((o / "tasks" / task / "labels" / split).glob("*.parquet"))])
            new = g.filter(pl.col(f"y_{task}").is_not_null()).select("shard", "event_id", y=pl.col(f"y_{task}").cast(pl.Boolean))
            j = old.join(new, on=["shard", "event_id"], how="full", coalesce=True)
            n_diff = j.filter(pl.col("y").is_not_null() & (pl.col("boolean_value").is_null() | (pl.col("boolean_value") != pl.col("y")))).height
            n_drop = j.filter(pl.col("y").is_null()).height
            print(f"[relabel] {site}/{task}: old rows {old.height}, new rows {new.height}, new-or-changed {n_diff}, dropped {n_drop}", flush=True)
            if n_diff or (site == "mgb" and n_drop):
                changed.add(task)
    for site in SITES:
        o, n = a.old / a.cut / site, a.new / a.cut / site
        rows, g = frames[site]
        split = "train" if site == "mgb" else "held_out"
        for task in TASKS:
            if task not in changed:
                link(n / "tasks" / task, o / "tasks" / task); continue
            for shard in sorted(rows["shard"].unique().to_list()):
                tl = n / "tasks" / task / "labels" / split / f"{shard}.parquet"; tl.parent.mkdir(parents=True, exist_ok=True)
                (g.filter((pl.col("shard") == shard) & pl.col(f"y_{task}").is_not_null()).sort("event_id")
                  .select("subject_id", prediction_time="label_time", boolean_value=pl.col(f"y_{task}").cast(pl.Boolean), event_id="event_id").write_parquet(tl))
    print(f"[relabel] tasks rebuilt from the new labels: {sorted(changed)}; all others symlinked")


if __name__ == "__main__":
    main()
