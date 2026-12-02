"""Generic head-fitting for the organ-failure benchmark.

For a model that yields a feature matrix X aligned to the sampled grid rows of a site
(labels_wide.parquet rows with sampled==True, in file order), this fits one logistic-regression
probe per task (12 tasks) on MGB:
  * MGB  : out-of-fold predictions with the stored GroupKFold(5) folds (fit on 4 folds, predict the 5th)
  * MIMIC/eICU (external): fit on ALL MGB sampled rows of the task, predict the external rows.
Predictions are written to BENCH_ROOT/preds/<model>/<site>.parquet with columns
subject_id, stay_id, prediction_time, fold, p_<organ>_<h>h (null when the row is not in that task).

Head: StandardScaler + LogisticRegression(C=1.0, max_iter=2000, class_weight=None) on dense
embeddings (same head as baseline_fms/eval/adapters/base.py), or sparse-aware LR for bag-of-codes.
Custom heads (e.g. LightGBM for PRISM) can be passed via `fit_predict`.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Callable
import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, MaxAbsScaler
from common import BENCH_ROOT, ORGANS, HORIZONS_H, N_FOLDS

# BENCH_HORIZONS=6,24 restricts a run to a subset of the horizon grid.  Same spirit as the two
# switches in load_grid: a no-op unless set.  Useful when a model only needs the headline
# horizons and refitting all 72 tasks would cost hours for columns nobody reads.
_H_ENV = os.environ.get("BENCH_HORIZONS", "")
_HORIZONS = [int(x) for x in _H_ENV.split(",") if x.strip()] if _H_ENV else list(HORIZONS_H)
assert set(_HORIZONS) <= set(HORIZONS_H), f"BENCH_HORIZONS {_HORIZONS} outside {HORIZONS_H}"
TASKS = [f"{o}_{h}h" for o in ORGANS for h in _HORIZONS]


def load_grid(site: str, sampled_only: bool = True) -> pl.DataFrame:
    """Benchmark grid rows.

    Two environment switches exist purely for the leakage lag-control (they are no-ops
    unless set, so normal runs are unaffected):
      BENCH_LAG_H=<hours>   shift every prediction_time BACKWARD by this many hours while
                            leaving the labels untouched.  Every embedder cuts its input at
                            `prediction_time`, so this makes each model predict the same
                            label from strictly older data.  A causal model loses only the
                            recency; a model reading past its cut-off collapses.
      BENCH_FLOOR_HOUR=1    not a control but a correction; see the comment below.
      BENCH_SUBSAMPLE=<n>   deterministic subject-level subsample, so the expensive
                            embedders can be re-extracted cheaply on identical rows.
    """
    lab = pl.read_parquet(BENCH_ROOT / "labels" / site / "labels_wide.parquet")
    if sampled_only:
        lab = lab.filter(pl.col("sampled"))
        # Benchmark rows are fitted out-of-fold on the frozen root's subject folds when the root
        # carries them (restrict_benchmark_to_retained.py); `fold` is the full grid's own split.
        if "fold_bench" in lab.columns:
            lab = lab.with_columns(fold=pl.col("fold_bench").cast(lab.schema["fold"]))
    n = int(os.environ.get("BENCH_SUBSAMPLE", "0"))
    if n:
        subj = lab.select("subject_id").unique().sort("subject_id")
        keep = subj.sample(min(n, subj.height), seed=7)
        lab = lab.join(keep, on="subject_id", how="semi")
    lag = float(os.environ.get("BENCH_LAG_H", "0"))
    if lag:
        lab = lab.with_columns(prediction_time=pl.col("prediction_time") - pl.duration(hours=lag))
    # BENCH_FLOOR_HOUR=1: cut at the last completed clock hour.  The MEDS views stamp vitals,
    # ventilation and medications at the START of their hour (tables_to_meds.hour_bin), so a
    # token stamped h can describe an event as late as h+59min; cutting at `time <= t_k` then
    # admits events after t_k.  Only tokens stamped before floor(t_k) are certain to precede it.
    # Set this for the MEDS-fed embedders; the heads must be fitted WITHOUT it.
    if os.environ.get("BENCH_FLOOR_HOUR", "") == "1":
        lab = lab.with_columns(prediction_time=pl.col("prediction_time").dt.truncate("1h") - pl.duration(microseconds=1))
    return lab.sort("subject_id", "stay_id", "k")


def lr_fit_predict(Xtr, ytr, Xte, C: float = 1.0):
    if sp.issparse(Xtr):
        sc = MaxAbsScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=3000, C=C, solver="liblinear")
    else:
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000, C=C)
    clf.fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def run_model(model: str, feats: dict[str, np.ndarray | sp.spmatrix], fit_predict: Callable = lr_fit_predict,
              sites=("mgb", "mimic", "eicu"), tasks=TASKS, verbose=True, per_task: bool = False) -> dict[str, Path]:
    """feats[site] must be aligned row-for-row with load_grid(site).
    per_task=True: fit_predict is a factory fit_predict(task) -> (Xtr, ytr, Xte) -> scores."""
    out_paths = {}
    factory = fit_predict if per_task else (lambda task: fit_predict)
    g_mgb = load_grid("mgb"); X_mgb = feats["mgb"]
    assert X_mgb.shape[0] == g_mgb.height, f"mgb feature rows {X_mgb.shape[0]} != grid {g_mgb.height}"
    for site in sites:
        if site not in feats:
            continue
        g = load_grid(site); X = feats[site]
        assert X.shape[0] == g.height, f"{site} feature rows {X.shape[0]} != grid {g.height}"
        preds = {}
        for task in tasks:
            fit_predict = factory(task)
            y_mgb = g_mgb[f"y_{task}"].to_numpy()
            m_tr_all = ~np.isnan(y_mgb.astype(float))
            p = np.full(g.height, np.nan)
            if site == "mgb":
                folds = g["fold"].to_numpy()
                for f in range(N_FOLDS):
                    tr = m_tr_all & (folds != f); te = m_tr_all & (folds == f)
                    if tr.sum() == 0 or te.sum() == 0 or len(np.unique(y_mgb[tr])) < 2:
                        continue
                    p[te] = fit_predict(X_mgb[tr], y_mgb[tr].astype(int), X[te])
            else:
                y = g[f"y_{task}"].to_numpy(); te = ~np.isnan(y.astype(float))
                if te.sum() and len(np.unique(y_mgb[m_tr_all])) == 2:
                    p[te] = fit_predict(X_mgb[m_tr_all], y_mgb[m_tr_all].astype(int), X[te])
            preds[f"p_{task}"] = p
            if verbose:
                from sklearn.metrics import roc_auc_score
                y = g[f"y_{task}"].to_numpy().astype(float); m = ~np.isnan(y) & ~np.isnan(p)
                auc = roc_auc_score(y[m], p[m]) if m.sum() and len(np.unique(y[m])) == 2 else float("nan")
                print(f"  [{model}/{site}] {task:12s} n={int(m.sum()):7d} pos={y[m].mean() if m.sum() else float('nan'):.3f} AUROC={auc:.3f}", flush=True)
        out = g.select("subject_id", "stay_id", "prediction_time", "fold").with_columns([pl.Series(k, v) for k, v in preds.items()])
        op = BENCH_ROOT / "preds" / model / f"{site}.parquet"; op.parent.mkdir(parents=True, exist_ok=True)
        out.write_parquet(op); out_paths[site] = op
    return out_paths
