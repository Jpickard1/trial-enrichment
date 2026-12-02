#!/usr/bin/env python
"""Check that the saved Frame C boosters reproduce the stored external-validation predictions.

For every task, loads models/prism_mgb_framec/lgbm_<task>.txt with its manifest, rebuilds the
input matrix from the manifest's ordered feature names, predicts every sampled grid row of each
external site, and compares with preds/prism_allrows/<site>.parquet (and, on the task's rows, with
preds/prism/<site>.parquet).  Also re-hashes the model file and the feature / label files against
the manifest.  Exits non-zero on any difference.

With --full it checks models/prism_mgb_framec_full/ against preds/prism_full_allrows and
preds/prism_full (features/prism_full, every label row).

Run: python verify_boosters.py [--full]
"""
from __future__ import annotations
import json
import sys
import numpy as np
import polars as pl
import lightgbm as lgb
from common import BENCH_ROOT
from probe_eval import TASKS
from run_prism import MODEL_DIR, MODEL_DIR_FULL, sha256_file

EXT = ("mimic", "eicu")


def main(full: bool = False) -> int:
    MODEL_DIR = MODEL_DIR_FULL if full else globals()["MODEL_DIR"]
    feat, name = ("prism_full", "prism_full") if full else ("prism", "prism")
    feats = {s: pl.read_parquet(BENCH_ROOT / "features" / feat / f"{s}.parquet") for s in EXT}
    allp = {s: pl.read_parquet(BENCH_ROOT / "preds" / f"{name}_allrows" / f"{s}.parquet") for s in EXT}
    taskp = {s: pl.read_parquet(BENCH_ROOT / "preds" / name / f"{s}.parquet") for s in EXT}
    for s in EXT:
        assert feats[s]["stay_id"].equals(allp[s]["stay_id"]) and feats[s]["prediction_time"].equals(allp[s]["prediction_time"]), f"{s}: row order differs"
    hashes = {}
    bad = 0; worst = 0.0; n_cmp = 0
    for task in TASKS:
        man = json.loads((MODEL_DIR / f"lgbm_{task}.json").read_text())
        mpath = MODEL_DIR / man["model_file"]
        ok_model = sha256_file(mpath) == man["model_sha256"]
        for rel, h in man["data_hash"]["files_sha256"].items():
            if rel not in hashes:
                hashes[rel] = sha256_file(BENCH_ROOT / rel)
            ok_model &= hashes[rel] == h
        bst = lgb.Booster(model_file=str(mpath))
        assert bst.feature_name() != [] and bst.num_feature() == man["n_features"]
        for s in EXT:
            X = feats[s].select(man["feature_names"]).to_numpy().astype(np.float32)
            p = bst.predict(X)
            ref = allp[s][f"p_{task}"].to_numpy()
            same_all = np.array_equal(p, ref)
            rt = taskp[s][f"p_{task}"].to_numpy(); m = ~np.isnan(rt)
            same_task = np.array_equal(p[m], rt[m])
            d = float(np.abs(p - ref).max()); worst = max(worst, d); n_cmp += len(p)
            if not (same_all and same_task and ok_model):
                bad += 1
                print(f"MISMATCH {task} {s}: all-rows identical={same_all} task-rows identical={same_task} hashes ok={ok_model} max|diff|={d:.3g}")
    print(f"[verify] {len(TASKS)} boosters x {len(EXT)} external sites: {n_cmp:,} predictions compared, "
          f"{bad} task-site pairs differ, max |difference| = {worst:.3g}; model and data hashes match the manifests: {bad == 0}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main("--full" in sys.argv[1:]))
