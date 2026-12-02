#!/usr/bin/env python
"""CEHR-BERT / CEHR-GPT frozen embeddings at the benchmark grid points.

Reuses eval/adapters/cehrbert.py (CLS hidden state) and cehrgpt.py ([LINEAR_PROB] last hidden
state) unchanged: their `embed_rows(rows)` takes a (subject_id, prediction_time) frame and returns
an aligned (N, D) matrix (zeros for non-convertible rows).  The meds_reader DB for each site must be
built from that site's harmonized MEDS (pipeline_cehr/01_meds_reader.sh with COHORT=<site>).
Output: BENCH_ROOT/embeddings/<cehrbert|cehrgpt>/<site>.npz (X, ok)
Run (cehr env): CUDA_VISIBLE_DEVICES=2 python embed_cehr.py <bert|gpt> <site> --model_dir <dir> --db <meds_reader dir>
"""
from __future__ import annotations
import argparse, importlib.util, os, sys, time
from pathlib import Path
import numpy as np
import polars as pl
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _pyc_fallback  # noqa: F401  (adapter sources are missing; see the module)
from common import BENCH_ROOT, MEDS_TIME_SHIFT_DAYS
from probe_eval import load_grid

ADAPTERS = Path(__file__).resolve().parent.parent / "eval" / "adapters"
sys.path.append(str(ADAPTERS))  # spawned workers `import cehr_common` (eval/adapters/cehr_common.pyc); appended so the installed cehrbert/cehrgpt packages are not shadowed
# The featurizer fans out over spawned worker processes that `import cehr_common` by name, so that
# module must be importable in the children (they inherit PYTHONPATH, not sys.path).  We expose a
# directory that contains ONLY a symlink to cehr_common.py -- putting the whole adapters dir on the
# path would shadow the installed `cehrbert` / `cehrgpt` packages with adapters/cehrbert.py.
# multiprocessing "spawn" ships the PARENT's sys.path to the children (PYTHONPATH alone is ignored),
# so the directory has to be on sys.path here.
_WORKER_PATH = Path(__file__).resolve().parent / "_cehr_worker_path"
sys.path.insert(0, str(_WORKER_PATH))
os.environ["PYTHONPATH"] = str(_WORKER_PATH) + os.pathsep + os.environ.get("PYTHONPATH", "")


def load_adapter(kind: str):
    name = "cehrbert" if kind == "bert" else "cehrgpt"
    spec = importlib.util.spec_from_file_location(name, ADAPTERS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.CehrBertLinearProbe if kind == "bert" else mod.CehrGptLinearProbe


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("kind", choices=["bert", "gpt"]); ap.add_argument("site")
    ap.add_argument("--model_dir", required=True); ap.add_argument("--db", required=True); ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=None); ap.add_argument("--max_rows", type=int, default=None); ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--n_workers", type=int, default=16); ap.add_argument("--out_name", default=None)
    a = ap.parse_args()
    cls = load_adapter(a.kind)
    kw = dict(model_dir=a.model_dir, db_path=a.db, device=a.device, n_workers=a.n_workers)
    if a.batch_size: kw["batch_size"] = a.batch_size
    adapter = cls(**kw)
    grid = load_grid(a.site)
    if a.max_rows: grid = grid.head(a.max_rows)
    # meds_reader holds the shifted epoch (see common.MEDS_TIME_SHIFT_DAYS)
    rows = grid.select("subject_id", prediction_time=pl.col("prediction_time") + pl.duration(days=MEDS_TIME_SHIFT_DAYS.get(a.site, 0)))
    Xs = []; t0 = time.time()
    for s in range(0, rows.height, a.chunk):
        Xs.append(adapter.embed_rows(rows.slice(s, a.chunk)))
        print(f"  [{a.kind}/{a.site}] {min(s + a.chunk, rows.height)}/{rows.height} ({time.time()-t0:.0f}s)", flush=True)
    X = np.concatenate(Xs, 0).astype(np.float32); ok = (np.abs(X).sum(1) > 0).astype(np.int8)
    name = a.out_name or ("cehrbert" if a.kind == "bert" else "cehrgpt")
    out = BENCH_ROOT / "embeddings" / name; out.mkdir(parents=True, exist_ok=True)
    np.savez(out / (f"{a.site}.npz" if not a.max_rows else f"{a.site}_smoke.npz"), X=X, ok=ok)
    print(f"[{name}/{a.site}] wrote {out} D={X.shape[1]} ok_frac={ok.mean():.3f} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
