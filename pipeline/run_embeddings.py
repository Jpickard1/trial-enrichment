"""Fit LR probes on saved FM embeddings (embeddings/<model>/<site>.npz) -> preds/<model>/<site>.parquet.
Usage: python run_embeddings.py <model> [sites...]"""
from __future__ import annotations
import sys
import numpy as np
from common import BENCH_ROOT
from probe_eval import run_model


def main(model: str, sites=("mgb", "mimic", "eicu")):
    feats = {}
    for s in sites:
        p = BENCH_ROOT / "embeddings" / model / f"{s}.npz"
        if p.exists():
            z = np.load(p); feats[s] = z["X"].astype(np.float32)
            # `ok` marks rows the model could embed; GenHPF's writer stores `row` instead, so fall
            # back to "row is non-zero" for a coverage read-out.
            ok = z["ok"] if "ok" in z.files else (np.abs(feats[s]).sum(1) > 0)
            print(f"[{model}/{s}] X={feats[s].shape} ok_frac={np.mean(ok):.3f}")
    run_model(model, feats, sites=list(feats))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ("mgb", "mimic", "eicu"))
