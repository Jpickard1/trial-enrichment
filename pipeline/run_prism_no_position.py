#!/usr/bin/env python
"""Sensitivity arm: PRISM (run_prism.py recipe, unchanged) without the two stay-position features.

hours_since_icu_admission and n_obs_so_far encode where a grid point sits in the stay rather than
physiology.  This refits every 6h and 24h cell without them, on the same rows, labels and folds
(MGB out-of-fold; MGB-fit applied unchanged to MIMIC and eICU), so the paired difference against
'prism' measures how much the published model leans on them.  Nothing in preds/prism or the
benchmark metrics CSV is touched: predictions go to preds/prism_no_position/.

It then fits one model per task on all MGB rows WITH the full feature set and writes the mean
absolute TreeSHAP attribution (LightGBM pred_contrib) per feature, computed on a fixed random
sample of MGB rows, so the rank of the two position features can be reported for the MGB-trained
models rather than for the single MIMIC-trained model of clock_feature_shortcut.py.

Run: BENCH_HORIZONS=6,24 conda run -n bench python run_prism_no_position.py
Out: preds/prism_no_position/<site>.parquet
     results/paired_delta_auroc_position.csv   prism minus prism_no_position, paired bootstrap
     results/shap_framec_mgb.csv               task, feature, mean_abs_shap, rank
"""
from __future__ import annotations
import numpy as np, pandas as pd, polars as pl, lightgbm as lgb
from joblib import Parallel, delayed
from common import BENCH_ROOT, SEED, SITES
from probe_eval import run_model, load_grid, TASKS
from run_prism import ID_COLS, CARDIO_LEAK, make_fit_predict
from paired_delta_auroc_framec import one_pair, bh

POSITION = ["hours_since_icu_admission", "n_obs_so_far"]
SHAP_ROWS = 5000


def shap_one(task: str, X: np.ndarray, y: np.ndarray, cols: list[str]) -> pd.DataFrame:
    drop = set(CARDIO_LEAK) if task.startswith("cardio") else set()
    idx = [i for i, c in enumerate(cols) if c not in drop]
    m = ~np.isnan(y.astype(float)); Xt, yt = X[m][:, idx], y[m].astype(int)
    clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, feature_fraction=0.8,
                             bagging_fraction=0.8, bagging_freq=1, n_jobs=8, verbose=-1, random_state=42,
                             scale_pos_weight=float((yt == 0).sum() / max(1, (yt == 1).sum())))
    clf.fit(Xt, yt)
    pick = np.random.default_rng(SEED).choice(len(Xt), min(SHAP_ROWS, len(Xt)), replace=False)
    contrib = clf.predict(Xt[pick], pred_contrib=True)[:, :-1]          # last column is the bias
    out = pd.DataFrame({"task": task, "feature": [cols[i] for i in idx], "mean_abs_shap": np.abs(contrib).mean(0)})
    out["rank"] = out.mean_abs_shap.rank(ascending=False, method="first").astype(int)
    out["n_features"] = len(idx)
    return out.sort_values("rank")


def shap_saved(task: str, X: np.ndarray, y: np.ndarray, cols: list[str], model_dir) -> pd.DataFrame:
    """shap_one on the SAVED booster of the task (run_prism.py) instead of a refit: the attribution
    is then of the reported model itself.  Same rows (the task's MGB training rows) and sample."""
    import json
    man = json.loads((model_dir / f"lgbm_{task}.json").read_text())
    names = man["feature_names"]; idx = [cols.index(c) for c in names]
    m = ~np.isnan(y.astype(float)); Xt = X[m][:, idx]
    assert len(Xt) == man["training"]["n_rows"], f"{task}: {len(Xt)} rows here, booster trained on {man['training']['n_rows']}"
    pick = np.random.default_rng(SEED).choice(len(Xt), min(SHAP_ROWS, len(Xt)), replace=False)
    contrib = lgb.Booster(model_file=str(model_dir / man["model_file"])).predict(Xt[pick], pred_contrib=True)[:, :-1]
    out = pd.DataFrame({"task": task, "feature": names, "mean_abs_shap": np.abs(contrib).mean(0)})
    out["rank"] = out.mean_abs_shap.rank(ascending=False, method="first").astype(int)
    out["n_features"] = len(names)
    return out.sort_values("rank")


def main() -> None:
    assert all(t.endswith(("_6h", "_24h")) for t in TASKS), "run with BENCH_HORIZONS=6,24"
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser(); ap.add_argument("--boosters", type=Path, default=None, help="SHAP from the saved boosters in this directory instead of refits")
    a = ap.parse_args()
    feats, cols = {}, None
    for s in SITES:
        df = pl.read_parquet(BENCH_ROOT / "features" / "prism" / f"{s}.parquet")
        cols = cols or [x for x in df.columns if x not in ID_COLS]
        feats[s] = df.select(cols).to_numpy().astype(np.float32)

    g = load_grid("mgb")
    if a.boosters:
        shap = [shap_saved(t, feats["mgb"], g[f"y_{t}"].to_numpy(), cols, a.boosters) for t in TASKS]
    else:
        shap = Parallel(n_jobs=2)(delayed(shap_one)(t, feats["mgb"], g[f"y_{t}"].to_numpy(), cols) for t in TASKS)
    pd.concat(shap).to_csv(BENCH_ROOT / "results" / "shap_framec_mgb.csv", index=False, float_format="%.6f")
    print("wrote shap_framec_mgb.csv", flush=True)

    keep = [c for c in cols if c not in POSITION]
    kidx = [cols.index(c) for c in keep]
    run_model("prism_no_position", {s: X[:, kidx] for s, X in feats.items()},
              fit_predict=lambda task: make_fit_predict(keep, task), sites=list(feats), per_task=True)

    rows = [r for s in SITES for r in one_pair("position", s, "prism", "prism_no_position")]
    df = pd.DataFrame(rows); df["q_bh"] = np.nan
    for _, ix in df[df.organ != "mean"].groupby("site").groups.items():
        df.loc[ix, "q_bh"] = bh(df.loc[ix, "p_two_sided"].to_numpy())
    df.to_csv(BENCH_ROOT / "results" / "paired_delta_auroc_position.csv", index=False, float_format="%.6f")
    print("wrote paired_delta_auroc_position.csv")


if __name__ == "__main__":
    main()
