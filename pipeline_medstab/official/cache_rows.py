#!/usr/bin/env python
"""Task caches for meds-tab-xgboost: cut the grid-gated matrices down to each task's at-risk rows.

`meds-tab-xgboost` expects, per task, matrices whose row i is label row i (`<task>/task_cache`).  The package's
own `meds-tab-cache-task` CLI makes them, but it derives the row index (`event_id`) by an as-of join against an
UN-gated tabularization (one row per event time).  Ours is gated on the benchmark grid rows, so the row index of
a label is already known: prepare.py wrote it as `event_id`.  This script does what cache-task does after that
join, with the package's own functions (`scripts.cache_task.generate_row_cached_matrix`, `utils.load_matrix`,
`utils.write_df`), and writes the same layout:

    <root>/<cut>/<site>/tasks/<task>/task_cache/<split>/<shard>/<window>/<code|value|static>/<agg>.npz

Run (medstab env, patched package on PYTHONPATH; see _env.sh): python cache_rows.py --cut floorhr --sites mgb [--tasks ...]
"""
from __future__ import annotations
import argparse
from pathlib import Path
import polars as pl
from MEDS_tabular_automl.scripts.cache_task import generate_row_cached_matrix
from MEDS_tabular_automl.utils import load_matrix, write_df

ORGANS = ("resp", "cardio", "renal", "liver", "coag", "cns")
TASKS = [f"{o}_{h}h" for h in (6, 24) for o in ORGANS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", required=True); ap.add_argument("--sites", nargs="+", default=["mgb"]); ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--root", type=Path, default=Path("/data/nguyenha/bfm/medstab_official"))
    a = ap.parse_args()
    for site in a.sites:
        view = a.root / a.cut / site
        files = sorted((view / "tabularize").rglob("*.npz"))
        assert files, f"no tabularized matrices under {view}"
        mats = {}
        for task in a.tasks:
            n = 0
            for fp in files:
                rel = fp.relative_to(view / "tabularize")            # <split>/<shard>/<window>/<type>/<agg>.npz
                split, shard = rel.parts[0], rel.parts[1]
                out = view / "tasks" / task / "task_cache" / rel
                if out.exists():
                    continue
                lab = pl.scan_parquet(view / "tasks" / task / "labels" / split / f"{shard}.parquet")
                n_grid = pl.scan_parquet(view / "grid_labels" / split / f"{shard}.parquet").select(pl.len()).collect().item()
                m = mats.get(fp)
                if m is None:
                    m = mats[fp] = load_matrix(fp)
                assert m.shape[0] == n_grid, f"{fp}: {m.shape[0]} rows, grid has {n_grid}"
                cut = generate_row_cached_matrix(m, lab)
                assert cut.shape[0] == lab.select(pl.len()).collect().item()
                out.parent.mkdir(parents=True, exist_ok=True)
                write_df(cut, out, do_compress=False, do_overwrite=False)
                n += 1
            print(f"[cache_rows] {a.cut}/{site}/{task}: {n} matrices written", flush=True)


if __name__ == "__main__":
    main()
