#!/usr/bin/env python
"""Restrict the benchmark subset of the regenerated root to the rows the frozen root also holds.

After restore_benchmark_sample.py the regenerated grid carries the old subject sample, but 0.1-0.4%
of its rows have no stored foundation-model embedding (rows the frozen grid did not contain).  The
benchmark is run on the RETAINED rows only, so every model is fitted and scored on rows that every
stored embedding covers.  This script rewrites, in BENCH_ROOT:

  labels/<site>/labels_wide{,_obscens}.parquet
        sampled_restored   the flag as restore_benchmark_sample.py left it (kept for the record)
        sampled            True on retained rows only: the benchmark rows of every script
        fold_bench         the frozen root's GroupKFold(5) fold of the row's subject, null off the
                           benchmark rows.  probe_eval.load_grid() returns it as `fold` for the
                           benchmark rows, so heads are fitted out-of-fold on the folds the stored
                           probes and the MEDS-Tab shards were built on.  `fold` itself (the
                           regenerated grid's own subject folds, used by run_prism.py --full) is
                           not changed.
  features/prism/<site>.parquet        benchmark rows of features/prism_full
  preds/prism_full_bench/<site>.parquet benchmark rows of preds/prism_full
  embeddings/<model>/<site>.npz        the frozen root's embeddings re-indexed to the new row order
  benchmark_subjects/embedding_row_map_<site>.parquet   new_row -> old_row (no nulls any more)

Idempotent.  Run: python restrict_benchmark_to_retained.py --old-root /data/nguyenha/bfm/mgb_bench
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import polars as pl
from common import BENCH_ROOT, SITES

MODELS = ["ethos", "genhpf", "cehrbert", "cehrgpt", "delphi"]
KEYS = ["stay_id", "k"]
SORT = ["subject_id", "stay_id", "k"]


def main(old: Path) -> None:
    for site in SITES:
        o = (pl.read_parquet(old / "labels" / site / "labels_wide.parquet", columns=SORT + ["fold", "sampled"])
               .filter(pl.col("sampled")).sort(SORT).with_row_index("old_row"))
        assert o.group_by("subject_id").agg(pl.col("fold").n_unique())["fold"].max() == 1
        for name in ("labels_wide", "labels_wide_obscens"):
            fp = BENCH_ROOT / "labels" / site / f"{name}.parquet"
            n = pl.read_parquet(fp)
            if "sampled_restored" not in n.columns:
                n = n.with_columns(sampled_restored=pl.col("sampled"))
            n = (n.drop([c for c in ("fold_bench", "_of") if c in n.columns])
                  .join(o.select(KEYS + [pl.col("fold").alias("_of")]), on=KEYS, how="left")
                  .with_columns(sampled=pl.col("sampled_restored") & pl.col("_of").is_not_null())
                  .with_columns(fold_bench=pl.when(pl.col("sampled")).then(pl.col("_of")).otherwise(None)).drop("_of"))
            first = [c for c in n.columns if not c.startswith("y_")]
            n.select(first + [c for c in n.columns if c.startswith("y_")]).write_parquet(fp)
            print(f"[{site}] {name}: rows={n.height} restored={int(n['sampled_restored'].sum())} benchmark (retained)={int(n['sampled'].sum())}", flush=True)
        full = pl.read_parquet(BENCH_ROOT / "labels" / site / "labels_wide.parquet", columns=SORT + ["prediction_time", "sampled"]).sort(SORT)
        sm = full["sampled"].to_numpy(); g = full.filter(pl.col("sampled"))
        # ---- PRISM features and full-grid predictions on the benchmark rows
        ft = pl.read_parquet(BENCH_ROOT / "features" / "prism_full" / f"{site}.parquet")
        assert ft.height == full.height and ft["stay_id"].equals(full["stay_id"]) and ft["k"].equals(full["k"])
        fb = ft.filter(pl.Series(sm))
        if "row" in fb.columns:
            fb = fb.with_columns(row=pl.int_range(pl.len(), dtype=pl.Int64))
        fb.write_parquet(BENCH_ROOT / "features" / "prism" / f"{site}.parquet")
        pr = pl.read_parquet(BENCH_ROOT / "preds" / "prism_full" / f"{site}.parquet")
        assert pr.height == full.height and pr["stay_id"].equals(full["stay_id"]) and pr["prediction_time"].equals(full["prediction_time"])
        pr.filter(pl.Series(sm)).write_parquet(BENCH_ROOT / "preds" / "prism_full_bench" / f"{site}.parquet")
        # ---- embeddings, re-indexed
        m = g.with_row_index("new_row").join(o.select(KEYS + ["old_row"]), on=KEYS, how="left").sort("new_row")
        assert m["old_row"].null_count() == 0
        m.select("new_row", "subject_id", "stay_id", "k", "prediction_time", "old_row").write_parquet(BENCH_ROOT / "benchmark_subjects" / f"embedding_row_map_{site}.parquet")
        idx = m["old_row"].to_numpy()
        for model in MODELS:
            src = old / "embeddings" / model / f"{site}.npz"
            if not src.exists():
                print(f"[{site}] {model}: NO STORED EMBEDDING FILE ({src})"); continue
            z = np.load(src)
            assert z["X"].shape[0] == o.height, f"{src}: {z['X'].shape[0]} rows, frozen grid has {o.height}"
            if "row" in z.files:
                assert (z["row"] == np.arange(o.height)).all()
            ok = z["ok"][idx] if "ok" in z.files else (np.abs(z["X"][idx]).sum(1) > 0).astype(np.int8)
            dst = BENCH_ROOT / "embeddings" / model / f"{site}.npz"; dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez(dst, X=z["X"][idx], ok=ok, old_row=idx)
            print(f"[{site}] {model}: {z['X'].shape} -> {z['X'][idx].shape} ok_frac={ok.mean():.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--old-root", required=True)
    main(Path(ap.parse_args().old_root))
