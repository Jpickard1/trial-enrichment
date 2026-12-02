#!/usr/bin/env python
"""A BENCH_ROOT whose "benchmark rows" are every label row of the grid, scored by the full-grid models.

Every downstream analysis script reads `labels_wide.parquet` rows with `sampled`, the features in
features/prism and the predictions in preds/prism.  This builds a root in which those three names
mean the full grid, so the same scripts, unchanged, analyse the full-grid models on full grids:

  labels/<site>/labels_wide{,_obscens}.parquet   copies with sampled = True on every row and no
                                                 fold_bench (so `fold` is the full grid's own split)
  features/prism           -> <src>/features/prism_full
  preds/prism              -> <src>/preds/prism_full            (run_prism.py --full)
  preds/prism_allrows      -> <src>/preds/prism_full_allrows
  harmonized, sofa         -> <src>/...                         (symlinks)
  sepsis/<site>/suspected_infection.parquet -> <src>/...        (rows.parquet: run sepsis_rows.py here)
  results/, preds/<other models>            real directories of this root

Run: python make_full_grid_view.py --src /data/nguyenha/bfm/mgb_bench_v2 --dst /data/nguyenha/bfm/mgb_bench_v2_full
"""
from __future__ import annotations
import argparse
from pathlib import Path
import polars as pl

SITES = ["mgb", "mimic", "eicu"]


def link(dst: Path, src: Path) -> None:
    assert src.exists(), src
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def main(src: Path, dst: Path) -> None:
    for d in ("harmonized", "sofa"):
        link(dst / d, src / d)
    link(dst / "features" / "prism", src / "features" / "prism_full")
    link(dst / "preds" / "prism", src / "preds" / "prism_full")
    link(dst / "preds" / "prism_allrows", src / "preds" / "prism_full_allrows")
    (dst / "results").mkdir(parents=True, exist_ok=True)
    for s in SITES:
        link(dst / "sepsis" / s / "suspected_infection.parquet", src / "sepsis" / s / "suspected_infection.parquet")
        for name in ("labels_wide", "labels_wide_obscens"):
            n = pl.read_parquet(src / "labels" / s / f"{name}.parquet")
            n = n.drop([c for c in ("fold_bench", "sampled_restored") if c in n.columns]).with_columns(sampled=pl.lit(True))
            out = dst / "labels" / s / f"{name}.parquet"; out.parent.mkdir(parents=True, exist_ok=True)
            n.write_parquet(out)
            print(f"[{s}] {name}: {n.height} rows", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--src", type=Path, required=True); ap.add_argument("--dst", type=Path, required=True)
    a = ap.parse_args(); main(a.src, a.dst)
