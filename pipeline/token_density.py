#!/usr/bin/env python
"""Per-row context instrumentation for the frozen foundation-model embeddings.

Every embedder cuts a subject's sequence at `prediction_time` and keeps the most recent part
that fits its context.  That bound is a count (tokens or events), not a duration, so the real
time an embedding looks back over depends on how densely the patient was charted.  This script
replays each embedder's truncation rule on the frozen benchmark grid -- no model forward pass --
and records, per grid row:

  n_avail     units (tokens / events / codes) available at or before prediction_time
  n_ctx       units that fit in the context actually embedded
  truncated   n_avail > n_ctx
  avail_h     hours from the earliest available unit to prediction_time
  lookback_h  hours from the earliest unit IN THE CONTEXT to prediction_time
  n_24h       units stamped within the 24 h before prediction_time (PRISM's window)

Truncation rules replayed (unit, budget):
  ethos     tokens; n_positions minus the static prefix (embed_ethos.py, ETHOS InferenceDataset)
  genhpf    events; last agg_max_seq_len events of the stay (pipeline_genhpf/embed_harmonized.py)
  delphi    ICD-10 codes; last block_size codes incl. the sex token (embed_delphi.py)
  cehrgpt   tokens; last max_len-1, advanced to the first [VS] inside that window if there is
            one (cehrgpt_data_processor.slice_out_input_sequence, fine-tuning branch)
  cehrbert  tokens; last max_position_embeddings-1, advanced to the first [VS] likewise
            (hf_dataset_collator.generate_start_end_index, non-pretraining branch)
CEHR-BERT carries dates at week resolution only, so its times are read off the CEHR-GPT
sequence of the same row at the same fractional position: both are built from the same
CehrBertPatient in the same event order and differ only in interleaved time tokens.

Out: BENCH_ROOT/token_density/<model>/<site>.parquet, aligned with probe_eval.load_grid(site).
Run: <model env>/bin/python token_density.py <model> <site> [model-specific paths]
     CEHR needs --cehr_common, a directory holding an importable cehr_common module.
"""
from __future__ import annotations
import argparse, glob, json, pickle, sys, time
from pathlib import Path
import numpy as np
import polars as pl
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BENCH_ROOT, MEDS_TIME_SHIFT_DAYS
from probe_eval import load_grid

US_H = 3.6e9
ETHOS_ROOT = Path("/data/nguyenha/bfm/clones/ethos-ares/data")
CEHR_ROOT = Path("/data/nguyenha/bfm/cehr_data")
CEHR_MAX_LEN = {"cehrgpt": 1024, "cehrbert": 512}   # adapter default / max_position_embeddings


def _frame(grid: pl.DataFrame, n_avail, n_ctx, avail_h, lookback_h, n_24h) -> pl.DataFrame:
    n_avail = np.asarray(n_avail, np.int64); n_ctx = np.asarray(n_ctx, np.int64)
    return grid.select("subject_id", "stay_id", "k").with_columns(
        n_avail=pl.Series(n_avail), n_ctx=pl.Series(n_ctx), truncated=pl.Series(n_avail > n_ctx),
        avail_h=pl.Series(np.asarray(avail_h, np.float64)).fill_nan(None),
        lookback_h=pl.Series(np.asarray(lookback_h, np.float64)).fill_nan(None),
        n_24h=pl.Series(np.asarray(n_24h, np.float64)).fill_nan(None))


def ethos(site: str, a) -> pl.DataFrame:
    import torch as th
    from safetensors.numpy import load_file
    tok_dir = Path(a.tokenized or ETHOS_ROOT / "tokenized" / f"{site}_all" / "all")
    ckpt = th.load(a.checkpoint or ETHOS_ROOT / "models" / "mgb_1gpu_12h" / "best_model.pt",
                   map_location="cpu", mmap=True, weights_only=False)
    static = pickle.load((tok_dir / "static_data.pickle").open("rb"))
    budget = ckpt["model_config"].n_positions - (len(next(iter(static.values()))) + 1)   # DOB takes 2
    times, pids, starts, off = [], [], [], 0
    for fp in sorted(tok_dir.glob("[0-9]*.safetensors")):                                 # ShardedData order
        z = load_file(fp)
        times.append(z["times"]); pids.append(z["patient_ids"]); starts.append(z["patient_offsets"] + off)
        off += len(z["times"])
    times = np.concatenate(times); pids = np.concatenate(pids); starts = np.concatenate(starts)
    ends = np.append(starts[1:], len(times)); pos = {int(p): i for i, p in enumerate(pids)}
    grid = load_grid(site); n = grid.height
    pred = grid.select((pl.col("prediction_time") + pl.duration(days=MEDS_TIME_SHIFT_DAYS.get(site, 0))).cast(pl.Int64))["prediction_time"].to_numpy()
    out = np.full((5, n), np.nan); out[:2] = 0
    for r, (s, p) in enumerate(zip(grid["subject_id"].to_list(), pred)):
        i = pos.get(int(s))
        if i is None:
            continue
        t = times[starts[i]:ends[i]]
        m = int(np.searchsorted(t, p, side="right"))
        if m == 0:
            continue
        c = min(m, budget)
        out[:, r] = (m, c, (p - t[0]) / US_H, (p - t[m - c]) / US_H, m - np.searchsorted(t[:m], p - 24 * US_H, side="left"))
    print(f"[ethos/{site}] budget={budget} tokens")
    return _frame(grid, *out)


def genhpf(site: str, a) -> pl.DataFrame:
    ev_dir = Path(a.events_dir or f"/data/nguyenha/bfm/genhpf_data/mgb_bench/prep_{site}/events")
    budget = json.load(open(ev_dir / "meta.json"))["max_event_size"]
    ev_min = np.load(ev_dir / "event_time_min.npy", mmap_mode="r")
    stays = {s: (lo, hi, it) for s, lo, hi, it in pl.read_parquet(ev_dir / "stays.parquet").select("stay_id", "ev_start", "ev_end", "intime").iter_rows()}
    grid = load_grid(site); n = grid.height
    out = np.full((5, n), np.nan); out[:2] = 0
    for r, (s, p) in enumerate(zip(grid["stay_id"].to_list(), grid["prediction_time"].to_list())):
        rec = stays.get(s)
        if rec is None:
            continue
        cut = int((p - rec[2]).total_seconds() // 60)
        t = np.asarray(ev_min[rec[0]:rec[1]])
        m = int(np.searchsorted(t, cut, side="right"))
        if m == 0:
            continue
        c = min(m, budget)
        out[:, r] = (m, c, (cut - t[0]) / 60, (cut - t[m - c]) / 60, m - np.searchsorted(t[:m], cut - 1440, side="left"))
    print(f"[genhpf/{site}] budget={budget} events")
    return _frame(grid, *out)


def delphi(site: str, a) -> pl.DataFrame:
    import torch
    ck = torch.load(a.checkpoint or sorted(glob.glob("/data/nguyenha/bfm/delphi_data/models/delphi_mgb_1gpu_12h_*/ckpt.pt"))[-1],
                    map_location="cpu", weights_only=False)
    budget = ck["model_args"]["block_size"]
    codes = [k for k in json.load(open(a.vocab or "/data/nguyenha/bfm/delphi_data/mgb/vocab.json")) if k != "__DEATH__"]
    dx = (pl.read_parquet(BENCH_ROOT / "harmonized" / site / "diagnoses.parquet")
            .with_columns(event_code=pl.lit("ICD10:") + pl.col("icd10").str.slice(0, 3))
            .filter(pl.col("event_code").is_in(codes)).select("subject_id", t=pl.col("time").cast(pl.Int64)).sort("subject_id", "t"))
    idx = {int(s[0]): g["t"].to_numpy() for s, g in dx.group_by("subject_id", maintain_order=True)}
    grid = load_grid(site); n = grid.height
    pred = grid.select(pl.col("prediction_time").cast(pl.Int64))["prediction_time"].to_numpy()
    out = np.full((5, n), np.nan); out[:2] = 1                                            # the sex token
    for r, (s, p) in enumerate(zip(grid["subject_id"].to_list(), pred)):
        t = idx.get(int(s))
        m = 0 if t is None else int(np.searchsorted(t, p, side="right"))
        if m == 0:
            continue
        c = min(m + 1, budget)
        first_ctx = t[0] if c == m + 1 else t[m + 1 - c]
        out[:, r] = (m + 1, c, (p - t[0]) / US_H, (p - first_ctx) / US_H, m - np.searchsorted(t[:m], p - 24 * US_H, side="left"))
    print(f"[delphi/{site}] budget={budget} codes")
    return _frame(grid, *out)


def _vs_start(is_vs: np.ndarray, budget: int) -> int:
    """First kept index: the tail of `budget` tokens, advanced to the first [VS] inside it."""
    L = len(is_vs)
    if L <= budget:
        return 0
    hit = np.flatnonzero(is_vs[L - budget:])
    return L - budget + (int(hit[0]) if len(hit) else 0)


def cehr(site: str, a) -> pl.DataFrame:
    """CEHR-GPT and CEHR-BERT together: one pass over the grid, two output frames."""
    sys.path.insert(0, a.cehr_common)
    import cehr_common
    from cehrbert.models.hf_models.tokenization_hf_cehrbert import CehrBertTokenizer
    tok = CehrBertTokenizer.from_pretrained(str(CEHR_ROOT / "models" / "cehrbert_mgb_1gpu_12h"))
    vs_bert = tok.convert_token_to_id("VS")
    if vs_bert == tok.oov_token_index:
        vs_bert = tok.convert_token_to_id("[VS]")
    db = a.db or str(CEHR_ROOT / f"{site}-meds_reader")
    grid = load_grid(site); n = grid.height
    rows = grid.select("subject_id", prediction_time=pl.col("prediction_time") + pl.duration(days=MEDS_TIME_SHIFT_DAYS.get(site, 0)))
    pred_s = rows["prediction_time"].dt.epoch("us").to_numpy() / 1e6
    g_out = np.full((5, n), np.nan); g_out[:2] = 0; b_out = g_out.copy()
    bg, bb = CEHR_MAX_LEN["cehrgpt"] - 1, CEHR_MAX_LEN["cehrbert"] - 1                    # [LINEAR_PROB] / [CLS]
    t0 = time.time()
    for s in range(0, n, a.chunk):
        sub = rows.slice(s, a.chunk)
        fg = {oi: ex for oi, _, ex in cehr_common.featurize(sub, "gpt", str(CEHR_ROOT / "models" / "cehrgpt_mgb_1gpu_12h"), db, a.n_workers)}
        fb = {oi: ex for oi, _, ex in cehr_common.featurize(sub, "bert", str(CEHR_ROOT / "models" / "cehrbert_mgb_1gpu_12h"), db, a.n_workers)}
        for oi, ex in fg.items():
            r = s + oi; p = pred_s[r]
            t = np.asarray(ex["epoch_times"], np.float64); L = len(t)
            st = _vs_start(np.asarray(ex["concept_ids"], object) == "[VS]", bg)
            g_out[:, r] = (L, L - st, (p - t[0]) / 3600, (p - t[st]) / 3600, int((t >= p - 86400).sum()))
            eb = fb.get(oi)
            if eb is None:
                continue
            ids = np.asarray(eb["input_ids"]); Lb = len(ids)
            sb = _vs_start(ids == vs_bert, bb)
            tb = t[min(L - 1, int(round(sb * L / Lb)))]                                   # see module docstring
            b_out[:, r] = (Lb, Lb - sb, (p - t[0]) / 3600, (p - tb) / 3600, (t >= p - 86400).sum() * Lb / L)
        print(f"  [cehr/{site}] {min(s + a.chunk, n)}/{n} ({time.time() - t0:.0f}s)", flush=True)
    print(f"[cehr/{site}] budget gpt={bg} bert={bb} tokens")
    return {"cehrgpt": _frame(grid, *g_out), "cehrbert": _frame(grid, *b_out)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model", choices=["ethos", "genhpf", "delphi", "cehr"]); ap.add_argument("site")
    for k in ("checkpoint", "tokenized", "events_dir", "vocab", "db", "cehr_common"):
        ap.add_argument(f"--{k}", default=None)
    ap.add_argument("--chunk", type=int, default=10000); ap.add_argument("--n_workers", type=int, default=12)
    a = ap.parse_args()
    res = globals()[a.model](a.site, a)
    for name, df in (res.items() if isinstance(res, dict) else [(a.model, res)]):
        out = BENCH_ROOT / "token_density" / name; out.mkdir(parents=True, exist_ok=True)
        df.write_parquet(out / f"{a.site}.parquet")
        emb = df.filter(pl.col("n_ctx") > 0)
        print(f"[{name}/{a.site}] rows={df.height} truncated={df['truncated'].mean():.3f} "
              f"median lookback_h={emb['lookback_h'].median():.1f} -> {out / (a.site + '.parquet')}")


if __name__ == "__main__":
    main()
