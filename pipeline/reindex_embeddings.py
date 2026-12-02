#!/usr/bin/env python
"""Copy one stored embedding set of the frozen root onto the benchmark rows of BENCH_ROOT.

restrict_benchmark_to_retained.py does this for embeddings/<model>; this is the same re-indexing
(benchmark_subjects/embedding_row_map_<site>.parquet: new_row -> old_row) for any other stored
set, e.g. the pre-correction hour-bin embeddings kept under embeddings_hourleak/.
Run: python reindex_embeddings.py --old-root /data/nguyenha/bfm/mgb_bench --src embeddings_hourleak/ethos --name ethos_hourleak
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import polars as pl
from common import BENCH_ROOT, SITES

ap = argparse.ArgumentParser(); ap.add_argument("--old-root", type=Path, required=True); ap.add_argument("--src", required=True); ap.add_argument("--name", required=True)
a = ap.parse_args()
for site in SITES:
    src = a.old_root / a.src / f"{site}.npz"
    if not src.exists():
        print(f"[{site}] no {src}"); continue
    idx = pl.read_parquet(BENCH_ROOT / "benchmark_subjects" / f"embedding_row_map_{site}.parquet").sort("new_row")["old_row"].to_numpy()
    z = np.load(src)
    n_old = pl.scan_parquet(a.old_root / "labels" / site / "labels_wide.parquet").filter(pl.col("sampled")).select(pl.len()).collect().item()
    assert z["X"].shape[0] == n_old, f"{src}: {z['X'].shape[0]} rows, frozen grid has {n_old}"
    ok = z["ok"][idx] if "ok" in z.files else (np.abs(z["X"][idx]).sum(1) > 0).astype(np.int8)
    dst = BENCH_ROOT / "embeddings" / a.name / f"{site}.npz"; dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, X=z["X"][idx], ok=ok, old_row=idx)
    print(f"[{site}] {a.src} -> embeddings/{a.name}: {z['X'][idx].shape} ok_frac={ok.mean():.4f}", flush=True)
