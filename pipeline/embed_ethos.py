#!/usr/bin/env python
"""ETHOS frozen embeddings at the benchmark grid points.

For every sampled grid row (subject_id, prediction_time) we take the subject's tokenized PHT
(static context + timeline), cut it causally at the last token with time <= prediction_time
(reusing _LabelDrivenDataset from eval/adapters/ethos.py, i.e. ETHOS's own InferenceDataset
context builder), run the frozen GPT and read the final-layer hidden state (transformer.ln_f
output, the vector lm_head reads) at the last position -> D=n_embd (768) embedding.
Rows whose subject is missing from the tokenized split or has no token before prediction_time
get a zero vector (and `ok`=0).
Output: BENCH_ROOT/embeddings/ethos/<site>.npz  (X [n,D] float32, ok [n] int8)
Run (ethos env):  CUDA_VISIBLE_DEVICES=0 python embed_ethos.py <site> --checkpoint <best_model.pt> --tokenized <dir>
The tokenized dir for external sites must be produced with the MGB vocab (ethos_tokenize vocab=<mgb train dir>).
"""
from __future__ import annotations
import argparse, importlib.util, sys, time
from pathlib import Path
import numpy as np
import polars as pl
import torch as th
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _pyc_fallback  # noqa: F401  (adapter sources are missing; see the module)
from common import BENCH_ROOT, MEDS_TIME_SHIFT_DAYS
from probe_eval import load_grid
from ethos.utils import load_model_checkpoint, setup_torch  # noqa: E402

_spec = importlib.util.spec_from_file_location("ethos_adapter", Path(__file__).resolve().parent.parent / "eval" / "adapters" / "ethos.py")
ethos_adapter = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ethos_adapter)
_LabelDrivenDataset = ethos_adapter._LabelDrivenDataset


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("site"); ap.add_argument("--checkpoint", required=True); ap.add_argument("--tokenized", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--max_rows", type=int, default=None); ap.add_argument("--out_name", default="ethos")
    a = ap.parse_args()
    grid = load_grid(a.site)
    if a.max_rows: grid = grid.head(a.max_rows)
    autocast = setup_torch(a.device, dtype="bfloat16" if "cuda" in a.device else "float32")
    ckpt = th.load(a.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    mc = ckpt["model_config"]; n_pos = mc.n_positions
    model, _ = load_model_checkpoint(a.checkpoint, map_location=a.device); model.to(a.device).eval()
    captured = {}
    model.transformer.ln_f.register_forward_hook(lambda m, i, o: captured.__setitem__("h", o))
    ds = _LabelDrivenDataset(a.tokenized, n_positions=n_pos)
    # grid times are in the harmonized (original) epoch; tokenized PHTs use the shifted one
    shift = MEDS_TIME_SHIFT_DAYS.get(a.site, 0)
    pred_us = grid.select((pl.col("prediction_time") + pl.duration(days=shift)).cast(pl.Int64))["prediction_time"].to_list()
    cov = ds.build_entries(list(zip(grid["subject_id"].to_list(), pred_us, range(grid.height))))
    print(f"[{a.site}] grid={grid.height} usable={cov['usable']} missing_subj={cov['missing_subject']} no_token={cov['no_token_before_time']}", flush=True)
    D = mc.n_embd; X = np.zeros((grid.height, D), dtype=np.float32); ok = np.zeros(grid.height, dtype=np.int8)
    t0 = time.time()
    with th.inference_mode():
        for i in range(len(ds)):
            tl, e = ds[i]
            x = tl.unsqueeze(0).to(a.device)
            with autocast:
                model(x)
            X[e["prediction_time"]] = captured["h"][0, -1].float().cpu().numpy(); ok[e["prediction_time"]] = 1
            if (i + 1) % 2000 == 0:
                print(f"  {i+1}/{len(ds)} ({time.time()-t0:.0f}s)", flush=True)
    out = BENCH_ROOT / "embeddings" / a.out_name; out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{a.site}.npz", X=X, ok=ok)
    print(f"[{a.site}] wrote {out / (a.site + '.npz')} ok_frac={ok.mean():.3f} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
