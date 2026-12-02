#!/usr/bin/env python
"""Frozen GenHPF embeddings at arbitrary prediction times for the MGB bench.

For every sampled grid row (labels_wide.parquet, sampled==True, canonical file
order = probe_eval.load_grid(site)) this builds the stay's event sequence causally
truncated to events with time <= prediction_time, keeps the LAST agg_max_seq_len
(256) events (same truncation the training data used), runs the frozen upstream
GenHPF encoder, and pools exactly like GenHPFPredictor.forward does before its task
heads: masked mean over the aggregator outputs. Rows with no events before the
prediction time get a zero vector.

Output: BENCH_ROOT/embeddings/genhpf/<site>.npz with
    X   float32 [n_rows, 128]   pooled representation (feeds the task heads)
    row int64   [n_rows]        0..n-1, aligned with load_grid(site)

Usage (inside the genhpf conda env):
    CUDA_VISIBLE_DEVICES=3 python embed_harmonized.py mgb \
        /data/nguyenha/bfm/genhpf_data/mgb_bench/models/genhpf_mgb_1gpu_12h/checkpoint_best.pt
    python embed_harmonized.py <site> <checkpoint> [--limit 500] [--batch_size 64] \
        [--device cuda] [--out custom.npz]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import polars as pl
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harmonized_ehr import EventStore  # also puts the upstream preprocess pkg on sys.path

MGB_BENCH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline")
sys.path.insert(0, os.path.abspath(MGB_BENCH_DIR))
from common import BENCH_ROOT  # noqa: E402

GENHPF_DATA = os.environ.get("GENHPF_DATA", "/data/nguyenha/bfm/genhpf_data")
MGB_GENHPF_DATA = os.path.join(GENHPF_DATA, "mgb_bench")

CLS_ID, SEP_ID, DUMMY_ID = 101, 102, 101  # Bio_ClinicalBERT [CLS]/[SEP]; upstream dummy
CLS_TYPE, SEP_TYPE = 5, 6


def load_model(checkpoint: str, device: str):
    """Rebuild the exact architecture from the checkpoint's saved cfg (upstream code)."""
    import genhpf.models as models  # populates MODEL_REGISTRY
    from omegaconf import OmegaConf

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(ckpt["cfg"])
    model = models.build_model(cfg.model)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()
    return model, cfg


@torch.no_grad()
def pooled_repr(model, input_ids, type_ids, dpe_ids):
    """Replicates GenHPFPredictor.forward up to (and including) the pooling that
    feeds final_proj: aggregator output, padded events zeroed, non-zero mean."""
    from genhpf.models.genhpf import GenHPF

    x, padding_mask = GenHPF.forward(
        model, input_ids=input_ids, type_ids=type_ids, dpe_ids=dpe_ids
    )
    if padding_mask is not None and padding_mask.any():
        x[padding_mask] = 0
    x = torch.div(x.sum(dim=1), (x != 0).sum(dim=1).clamp(min=1))
    return x


def build_hi(toks, typs, dps, L):
    """events (ragged lists) -> hi arrays [n_ev, 3, L] with CLS/SEP, like data.h5."""
    n = len(toks)
    hi = np.zeros((n, 3, L), dtype=np.int64)
    for k in range(n):
        t = toks[k]
        m = min(len(t), L - 2)
        hi[k, 0, 0], hi[k, 0, 1 : m + 1], hi[k, 0, m + 1] = CLS_ID, t[:m], SEP_ID
        hi[k, 1, 0], hi[k, 1, 1 : m + 1], hi[k, 1, m + 1] = CLS_TYPE, typs[k][:m], SEP_TYPE
        hi[k, 2, 1 : m + 1] = dps[k][:m]
    return hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("site", choices=["mgb", "mimic", "eicu"])
    ap.add_argument("checkpoint")
    ap.add_argument("--events_dir", default=None,
                    help="event store dir (default: <MGB_GENHPF_DATA>/prep_<site>/events)")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="only embed the first N grid rows (test)")
    ap.add_argument("--out", default=None, help="output .npz (default BENCH_ROOT/embeddings/genhpf/<site>.npz)")
    args = ap.parse_args()

    events_dir = args.events_dir or os.path.join(MGB_GENHPF_DATA, f"prep_{args.site}", "events")
    store = EventStore(events_dir)
    max_tok = store.meta["max_event_token_len"]  # 192, = model encoder_max_seq_len
    max_ev = store.meta["max_event_size"]        # 256, = model agg_max_seq_len

    model, cfg = load_model(args.checkpoint, args.device)
    assert int(cfg.model.encoder_max_seq_len) == max_tok, (
        f"model encoder_max_seq_len={cfg.model.encoder_max_seq_len} != store {max_tok}")
    max_ev = min(max_ev, int(cfg.model.agg_max_seq_len))
    dim = int(cfg.model.agg_embed_dim)

    grid = (
        pl.read_parquet(BENCH_ROOT / "labels" / args.site / "labels_wide.parquet")
        .filter(pl.col("sampled"))
        .select("subject_id", "stay_id", "prediction_time")
    )
    n_total = grid.height
    if args.limit:
        grid = grid.head(args.limit)
    # causal cut in minutes from intime (event store times are minutes from intime)
    intime = {s: t for s, t in zip(store.stays["stay_id"], store.stays["intime"])}
    rows = list(
        zip(
            range(grid.height),
            grid["stay_id"].to_list(),
            grid["prediction_time"].to_list(),
        )
    )

    X = np.zeros((grid.height, dim), dtype=np.float32)
    n_empty, n_nostay = 0, 0

    # sort by event count to reduce padding waste, batch, restore order via row idx
    prepped = []
    for ridx, stay_id, ptime in rows:
        it = intime.get(stay_id)
        if it is None:
            n_nostay += 1
            continue
        cut_min = int((ptime - it).total_seconds() // 60)
        toks, typs, dps = store.causal_events(stay_id, cut_min, max_ev)
        if len(toks) == 0:
            n_empty += 1
            continue
        prepped.append((ridx, toks, typs, dps))
    prepped.sort(key=lambda p: len(p[1]))

    bs = args.batch_size
    for i in range(0, len(prepped), bs):
        batch = prepped[i : i + bs]
        n_ev_max = max(len(b[1]) for b in batch)
        inp = np.zeros((len(batch), n_ev_max, 3, max_tok), dtype=np.int64)
        for j, (_, toks, typs, dps) in enumerate(batch):
            hi = build_hi(toks, typs, dps, max_tok)
            inp[j, : len(toks)] = hi
            # upstream collator: dummy token at position 0 of fully-padded events
            inp[j, len(toks) :, 0, 0] = DUMMY_ID
        t = torch.from_numpy(inp).to(args.device)
        reps = pooled_repr(model, t[:, :, 0, :], t[:, :, 1, :], t[:, :, 2, :])
        for j, (ridx, *_rest) in enumerate(batch):
            X[ridx] = reps[j].float().cpu().numpy()
        if (i // bs) % 50 == 0:
            print(f"  {i + len(batch)}/{len(prepped)} rows embedded", flush=True)

    out = args.out or str(BENCH_ROOT / "embeddings" / "genhpf" / f"{args.site}.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if args.limit and args.limit < n_total:
        out = out.replace(".npz", f"_first{grid.height}.npz")
    np.savez_compressed(out, X=X, row=np.arange(grid.height, dtype=np.int64))
    print(
        f"[embed] site={args.site} rows={grid.height} (of {n_total}) dim={dim} "
        f"empty={n_empty} stay_missing={n_nostay} -> {out}"
    )
    print(f"[embed] X stats: mean|x|={np.abs(X).mean():.4f}, zero rows={int((np.abs(X).sum(1) == 0).sum())}")


if __name__ == "__main__":
    main()
