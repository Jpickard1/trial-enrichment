#!/usr/bin/env python
"""LEAKAGE ABLATION: run_prism_features_lgbm.py with the off-by-one fix DELIBERATELY REMOVED.

Identical to run_prism_features_lgbm.py in every respect except the join: benchmark row k reads
PRISM bin k instead of bin k-1, which is what the pipeline did before commit 82ca48c.  PRISM bin k
covers the 6 hours AFTER t_k, i.e. exactly the window the 6h label is computed from, so this arm
measures how much discrimination that look-ahead was worth.  Same rows, same labels, same folds,
same hyper-parameters: the join is the only thing that differs.

This exists to quantify the inflation for the manuscript. It is NOT a model anyone should use.

Original docstring follows.

PRISM-features-LGBM: LightGBM on PRISM's 231 engineered features.

The like-for-like PRISM row: PRISM's own head (LightGBM, PRISM's hyper-parameters and
scale_pos_weight) on PRISM's own 231 features, but trained on the SAME benchmark labels, rows and
folds as every other model in the table.  Paired with PRISM-features-LR this isolates the head
(LightGBM vs logistic regression) with the representation and the target held fixed.

Identical to the FM probe harness in every other respect: the same benchmark grid rows, the same
stored GroupKFold(5)-by-subject folds (out-of-fold on MGB, MGB-fit -> external elsewhere), the
same corrected labels, the same StandardScaler + LogisticRegression(C=1) head.

Two PRISM-specific details are preserved:
  * the cardiovascular models drop the vasopressor leakage features, as in PRISM training
    (eicu_features.get_feature_columns(organ="cardio") -> 224 columns);
  * missing values are passed through as NaN, which LightGBM handles natively.

Run: python run_prism_features_lgbm.py
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/shared_core")   # this checkout
import eicu_features                                    # noqa: E402
from common import BENCH_ROOT                            # noqa: E402
from probe_eval import load_grid, run_model, TASKS       # noqa: E402

PRISM_WORK = "/data/nguyenha/bfm/prism_mgb"
JOIN = ["subject_id", "visit_id", "day", "icu_day"]
ANCHOR = pd.Timestamp("2000-01-01")


def site_matrix(site: str):
    """PRISM's 231-column feature store aligned row-for-row with load_grid(site)."""
    g = load_grid(site)
    key = g.select(["subject_id", "stay_id", "k"]).to_pandas().rename(
        columns={"stay_id": "visit_id", "k": "icu_day"})
    # OFF-BY-ONE FIX 2026-08-27: PRISM's `icu_day = k` names the INTERVAL [t_k, t_k+6h), i.e.
    # the 6 hours AFTER the benchmark's prediction instant t_k -- and that interval is exactly
    # what the 6h label is computed from.  Benchmark row k must read PRISM bin k-1, the bin
    # ending at t_k.  (mgb_score.py carries the same fix; this copy was missed first time.)
    # NO SHIFT: this is the bug, reintroduced on purpose. See the module docstring.
    key["day"] = ANCHOR + pd.to_timedelta(key["icu_day"], unit="D")
    feats = pd.read_parquet(f"{PRISM_WORK}/{site}/6h/{site}_6h_features_fmgrid.parquet")
    od = key.merge(feats, on=JOIN, how="left")
    assert len(od) == g.height, f"{site}: {len(od)} != {g.height}"
    cols_all = eicu_features.get_feature_columns(od)                  # 231
    cols_cardio = eicu_features.get_feature_columns(od, organ="cardio")  # 224
    return od[cols_all].to_numpy(np.float32), cols_all, cols_cardio


def make_fit_predict(cols_all, cols_cardio, task: str):
    keep = [i for i, c in enumerate(cols_all)
            if c in (cols_cardio if task.startswith("cardio") else cols_all)]

    def fp(Xtr, ytr, Xte):
        ytr = np.asarray(ytr)
        spw = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))   # PRISM's imbalance handling
        clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31,
                                 max_depth=6, min_child_samples=50, subsample=0.8,
                                 colsample_bytree=0.8, scale_pos_weight=spw, n_jobs=16,
                                 verbose=-1, random_state=42)
        clf.fit(Xtr[:, keep], ytr)          # LightGBM consumes NaN natively; no imputation
        return clf.predict_proba(Xte[:, keep])[:, 1]
    return fp


def main():
    feats, cols_all, cols_cardio = {}, None, None
    for s in ["mgb", "mimic", "eicu"]:
        X, cols_all, cols_cardio = site_matrix(s)
        feats[s] = X
        print(f"[{s}] X={X.shape} ({len(cols_all)} features, cardio uses {len(cols_cardio)})",
              flush=True)
    run_model("prism_features_lgbm_unshifted", feats,
              fit_predict=lambda t: make_fit_predict(cols_all, cols_cardio, t),
              sites=list(feats), per_task=True)

if __name__ == "__main__":
    main()
