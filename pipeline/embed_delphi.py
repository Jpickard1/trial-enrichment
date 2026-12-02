#!/usr/bin/env python
"""Delphi-2M frozen embeddings at the benchmark grid points (harmonized-table version of
eval/adapters/delphi.py: same model loading, same causal cut, same ln_f last-token read-out).

Sequences are rebuilt exactly as tables_to_delphi.py builds train.bin (ICD-10 3-char events at the
harmonized diagnosis time, sex token first, age_days from age at first ICU intime), cut at events
with time <= prediction_time, truncated to the last block_size tokens, left-padded with 0.
Output: BENCH_ROOT/embeddings/delphi/<site>.npz (X [n,n_embd], ok [n])
Run (delphi env): CUDA_VISIBLE_DEVICES=3 python embed_delphi.py <site> --checkpoint <ckpt.pt> --vocab <mgb/vocab.json>
--out_name / --out_dir redirect the output (default BENCH_ROOT/embeddings/delphi); an existing output file
is never overwritten unless --force is given.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import polars as pl
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, "/data/nguyenha/bfm/clones/Delphi")
from model import Delphi, DelphiConfig  # noqa: E402
from common import BENCH_ROOT
from probe_eval import load_grid
from tables_to_delphi import build_events, TOK_FEMALE, TOK_MALE


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("site"); ap.add_argument("--checkpoint", required=True); ap.add_argument("--vocab", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--chunk", type=int, default=512); ap.add_argument("--max_rows", type=int, default=None)
    ap.add_argument("--out_name", default="delphi"); ap.add_argument("--out_dir", type=Path, default=None); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = a.out_dir or BENCH_ROOT / "embeddings" / a.out_name; dst = out / (f"{a.site}.npz" if not a.max_rows else f"{a.site}_smoke.npz")
    if dst.exists() and not a.force:
        sys.exit(f"[delphi/{a.site}] {dst} exists; refusing to overwrite (pass --force)")
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False); margs = ck["model_args"]
    cfg = DelphiConfig(**{k: margs[k] for k in ("n_layer", "n_head", "n_embd", "block_size", "bias", "vocab_size", "dropout", "token_dropout", "t_min", "mask_ties", "ignore_tokens")})
    model = Delphi(cfg); model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}, strict=True); model.eval().to(a.device)
    cap = {}; model.transformer.ln_f.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o))
    code2tok = {k: int(v) for k, v in json.load(open(a.vocab)).items() if k != "__DEATH__"}
    pt, dx = build_events(a.site)
    dx = dx.filter(pl.col("event_code").is_in(list(code2tok))).with_columns(tok=pl.col("event_code").replace_strict(code2tok, return_dtype=pl.Int64))
    # attach event time for causal cut: rebuild from harmonized diagnoses (same order as build_events)
    hd = BENCH_ROOT / "harmonized" / a.site
    first_in = pl.read_parquet(hd / "icustays.parquet").group_by("subject_id").agg(pl.col("intime").min().alias("first_intime"))
    dxt = (pl.read_parquet(hd / "diagnoses.parquet").with_columns(event_code=pl.lit("ICD10:") + pl.col("icd10").str.slice(0, 3))
           .filter(pl.col("event_code").is_in(list(code2tok))).join(first_in, on="subject_id").join(pt.select("subject_id", "age"), on="subject_id")
           .with_columns(tok=pl.col("event_code").replace_strict(code2tok, return_dtype=pl.Int64),
                         age_days=pl.col("age").fill_null(60.0) * 365.25 + (pl.col("time") - pl.col("first_intime")).dt.total_seconds() / 86400.0,
                         t_us=pl.col("time").cast(pl.Int64))
           .sort("subject_id", "age_days"))
    idx = {}
    for sid, g in dxt.group_by("subject_id", maintain_order=True):
        idx[int(sid[0])] = (g["tok"].to_numpy(), g["age_days"].to_numpy().astype(np.float32), g["t_us"].to_numpy())
    sex = dict(zip(pt["subject_id"].to_list(), [TOK_FEMALE if s == "F" else TOK_MALE for s in pt["sex"].to_list()]))
    grid = load_grid(a.site)
    if a.max_rows: grid = grid.head(a.max_rows)
    sids = grid["subject_id"].to_list(); pus = grid.select(pl.col("prediction_time").cast(pl.Int64))["prediction_time"].to_list()
    bs = cfg.block_size; seqs = []
    for s, p in zip(sids, pus):
        st = sex.get(int(s), TOK_MALE); rec = idx.get(int(s))
        if rec is None:
            seqs.append((np.array([st]), np.array([0.0], np.float32), 0)); continue
        keep = rec[2] <= p; toks, ages = rec[0][keep], rec[1][keep]
        if toks.size == 0:
            seqs.append((np.array([st]), np.array([0.0], np.float32), 0)); continue
        t = np.concatenate(([st], toks)); ag = np.concatenate(([ages.min()], ages)).astype(np.float32)
        seqs.append((t[-bs:], ag[-bs:], 1))
    X = np.zeros((len(seqs), cfg.n_embd), np.float32); ok = np.array([s[2] for s in seqs], np.int8); t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(seqs), a.chunk):
            b = seqs[i:i + a.chunk]; L = max(len(t) for t, _, _ in b)
            ti = np.zeros((len(b), L), np.int64); ag = np.zeros((len(b), L), np.float32)
            for j, (t, g, _) in enumerate(b):
                ti[j, L - len(t):] = t; ag[j, L - len(t):] = g
            model(torch.from_numpy(ti).to(a.device), torch.from_numpy(ag).to(a.device))
            X[i:i + len(b)] = cap["h"][:, -1, :].float().cpu().numpy()
    out.mkdir(parents=True, exist_ok=True); np.savez(dst, X=X, ok=ok)
    print(f"[delphi/{a.site}] wrote {dst} ok_frac={ok.mean():.3f} rows={len(seqs)} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
