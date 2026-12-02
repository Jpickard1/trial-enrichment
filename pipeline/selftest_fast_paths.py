#!/usr/bin/env python
"""Checks of the fast code paths added for full-grid runs against the implementations they replace.

  enrichment_framec.boot            vs boot_reference            (must agree exactly: same draws)
  enrichment_framec_v2.prism_curve  vs prism_curve_reference     (must agree exactly)
  metrics._one_task_fast            vs the row-resampling _one_task (identical: same draws)
  paired_delta_auroc_framec.delta_fast vs delta_reference       (floating-point error)
Run on the benchmark rows: python selftest_fast_paths.py [model] [site]
"""
from __future__ import annotations
import sys
import numpy as np
import polars as pl
import enrichment_framec as E
import enrichment_framec_v2 as E2
import metrics as M
from common import BENCH_ROOT, ORGANS, SEED

model = sys.argv[1] if len(sys.argv) > 1 else "prism"; site = sys.argv[2] if len(sys.argv) > 2 else "mgb"
d = E.load(site, model, 24)
for organ in ORGANS:
    sub = d[d[f"y_{organ}_24h"].notna() & d[f"p_{organ}_24h"].notna()].copy().rename(columns={f"y_{organ}_24h": "y"})
    sub["y"] = sub["y"].astype(int)
    p = E.calibrate(sub[f"p_{organ}_24h"].to_numpy(float), sub["y"].to_numpy(), sub["fold"].to_numpy())
    onset = E.onset_k(d, organ)
    a, b = E2.prism_curve(sub, p, onset), E2.prism_curve_reference(sub, p, onset)
    assert np.array_equal(a.thr, b.thr) and np.allclose(a.precision, b.precision, equal_nan=True, rtol=0, atol=1e-12) and np.allclose(a.recall, b.recall, equal_nan=True, rtol=0, atol=1e-12), organ
    for flag in (p >= 0.3, sub["sofa_total"].fillna(0).to_numpy() >= 2):
        st = E.stay_table(sub, flag, onset)
        x, y = E.boot(st, n_boot=200), E.boot_reference(st, n_boot=200)
        assert all(np.isclose(x[k], y[k], rtol=0, atol=1e-12, equal_nan=True) for k in x), (organ, x, y)
    print(f"[{site}/{organ}] prism_curve ({len(a)} thresholds) and boot: identical", flush=True)
lab = pl.read_parquet(BENCH_ROOT / "labels" / site / "labels_wide.parquet").filter(pl.col("sampled"))
pr = pl.read_parquet(BENCH_ROOT / "preds" / model / f"{site}.parquet")
df = pr.join(lab.select(["subject_id", "stay_id", "prediction_time", "y_cardio_24h", "y_liver_6h"]), on=["subject_id", "stay_id", "prediction_time"])
for t in ("cardio_24h", "liver_6h"):
    slow = (M._one_task_slow if hasattr(M, "_one_task_slow") else M._one_task)(t, df, 1000, SEED); fast = M._one_task_fast(t, df, 1000, SEED)
    for k in ("auroc", "auprc", "sens", "spec", "brier"):
        assert abs(slow[k] - fast[k]) < 1e-12
        print(f"  {t} {k}: point {fast[k]:.4f}  CI row-resampling [{slow[k+'_lo']:.4f}, {slow[k+'_hi']:.4f}]  weighted [{fast[k+'_lo']:.4f}, {fast[k+'_hi']:.4f}]")
import paired_delta_auroc_framec as PD
y = df["y_cardio_24h"].to_numpy().astype(float); pa = df["p_cardio_24h"].to_numpy().astype(float); ok = np.isfinite(y) & np.isfinite(pa)
rng = np.random.default_rng(0); pb = pa + rng.normal(0, 0.05, len(pa)); pb[::7] = np.round(pb[::7], 1)      # a second arm with ties
subj, inv = np.unique(df["subject_id"].to_numpy(), return_inverse=True)
picks = np.stack([np.bincount(rng.integers(0, len(subj), len(subj)), minlength=len(subj)) for _ in range(60)])
a, b = PD.delta_fast(y[ok].astype(int), pa[ok], pb[ok], inv[ok], picks), PD.delta_reference(y[ok].astype(int), pa[ok], pb[ok], inv[ok], picks)
assert np.allclose(a, b, rtol=0, atol=1e-9), np.abs(a - b).max()
print(f"paired dAUROC: fast and sklearn replicates agree, max |diff| = {np.abs(a - b).max():.2e}")
print("SELFTEST OK")
