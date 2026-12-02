#!/usr/bin/env python
"""Head and baseline controls on PRISM's own 249-feature matrix (features/prism/<site>.parquet).

The representation-vs-head decomposition used to be run on an older 231-feature store.  These
rows put it on the matrix the reported model is trained on, so the only thing that varies is
the head:
  prism249_lr       the foundation models' head (median imputation fitted on the training rows,
                    StandardScaler, LogisticRegression C=1) on the 249 features
  prism249_lgbm_reg LightGBM with the 231-store recipe's regularisation (max_depth=6,
                    min_child_samples=50) on the 249 features; `prism` itself uses library
                    defaults for both.  Separates hyper-parameters from features in the
                    AUPRC gap between the two boosted rows.
  lab_baseline      per organ, logistic regression on the defining measure alone: last value,
                    24 h change, hours since measured and the measured flag.  The question it
                    answers is how much of each task is one variable crossing a fixed threshold.
The cardiovascular models drop the vasopressor features, as in run_prism.py.

Run: BENCH_HORIZONS=6,24 conda run -n bench python run_prism_heads249.py [model ...]
"""
from __future__ import annotations
import sys
import numpy as np
import polars as pl
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from common import BENCH_ROOT
from probe_eval import run_model
from run_prism import ID_COLS, CARDIO_LEAK

DEFINING = {"resp": ["pao2", "spo2"], "coag": ["platelets"], "liver": ["bilirubin_total"],
            "cardio": ["mbp"], "cns": ["gcs_total"], "renal": ["creatinine"]}


def lr_head(idx):
    def fp(Xtr, ytr, Xte):
        a, b = Xtr[:, idx], Xte[:, idx]
        med = np.nanmedian(a, axis=0); med = np.where(np.isnan(med), 0.0, med)
        a = np.where(np.isnan(a), med, a); b = np.where(np.isnan(b), med, b)
        sc = StandardScaler().fit(a)
        return LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(a), ytr).predict_proba(sc.transform(b))[:, 1]
    return fp


def lgbm_reg_head(idx):
    def fp(Xtr, ytr, Xte):
        ytr = np.asarray(ytr); spw = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))
        clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, max_depth=6, min_child_samples=50,
                                 subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw, n_jobs=16, verbose=-1, random_state=42)
        return clf.fit(Xtr[:, idx], ytr).predict_proba(Xte[:, idx])[:, 1]
    return fp


def main(models):
    feats, cols = {}, None
    for s in ("mgb", "mimic", "eicu"):
        df = pl.read_parquet(BENCH_ROOT / "features" / "prism" / f"{s}.parquet")
        cols = cols or [c for c in df.columns if c not in ID_COLS]
        feats[s] = df.select(cols).to_numpy().astype(np.float32)
    print(f"{len(cols)} features", flush=True)

    def all_idx(task):
        drop = set(CARDIO_LEAK) if task.startswith("cardio") else set()
        return [i for i, c in enumerate(cols) if c not in drop]

    def lab_idx(task):
        ms = DEFINING[task.rsplit("_", 1)[0]]
        return [cols.index(f"{m}_{s}") for m in ms for s in ("last", "delta_24h", "hours_since", "measured")]

    spec = {"prism249_lr": lambda t: lr_head(all_idx(t)), "prism249_lgbm_reg": lambda t: lgbm_reg_head(all_idx(t)),
            "lab_baseline": lambda t: lr_head(lab_idx(t))}
    for m in models or list(spec):
        if m == "prism_floorhr":
            # PRISM's own head on the measure features recomputed at the last completed clock hour
            # (features_prism.py under BENCH_FLOOR_HOUR=1): the information set the hour-binned
            # foundation-model streams are cut to.  SOFA and context columns are as in `prism`.
            from run_prism import make_fit_predict
            alt = {s: pl.read_parquet(BENCH_ROOT / "features" / "prism_floorhr" / f"{s}.parquet").select(cols).to_numpy().astype(np.float32)
                   for s in feats}
            run_model(m, alt, fit_predict=lambda t: make_fit_predict(cols, t), sites=list(alt), per_task=True)
            continue
        run_model(m, feats, fit_predict=spec[m], sites=list(feats), per_task=True)


if __name__ == "__main__":
    main(sys.argv[1:])
