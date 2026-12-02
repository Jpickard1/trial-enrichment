#!/usr/bin/env python
"""Phase 6 -- cross-site shortcut learning: MIMIC-trained cardiovascular model, short horizon.

Per the task: investigate whether a MIMIC-trained cardio model relies on clock/context features
(hours_since_icu_admission -- the only such feature actually fed to the model; see note below) as
a shortcut, by (a) SHAP-ranking that feature's contribution, and (b) a sensitivity analysis:
refit with it removed, compare {MIMIC OOF, external MGB, external eICU} performance for both arms.
This does NOT touch the primary PRISM model (which stays MGB-trained, full features, unmodified);
it is a separate, additive robustness analysis, as instructed.

Note on scope (verified in PRISM_AUDIT.md / PRISM_feature_temporality_audit.csv): the mgb_bench
PRISM re-implementation's `ID_COLS` already EXCLUDES the raw grid index `k`/icu_day from the
feature matrix (run_prism.py:15) -- so "ICU-day variables" are not actually a live shortcut
channel in this pipeline's current features. The one real candidate clock feature is the
continuous `hours_since_icu_admission`. This script's ablation therefore targets exactly that
column (dropping it is the whole "no_clock" arm).

Design (mirrors run_prism.py / probe_eval.run_model's logic exactly, but with MIMIC, not MGB, as
the training site -- probe_eval.run_model hardcodes "mgb" as the reference/training site, so it is
not reused directly; the fold/external-scoring logic below is a faithful copy of the same
convention: GroupKFold(5) OOF on the training site, fit-on-all-training-rows -> score externally,
no retraining per site):
  - MIMIC: GroupKFold(5) OOF (same convention/seed as everywhere else in this benchmark)
  - MGB, eICU: fit on ALL sampled MIMIC rows, score externally (no retraining)
Predictions are written to preds/prism_mimic_trained_{full,no_clock}/<site>.parquet and scored with
metrics.py's UNMODIFIED evaluate() for full methodological parity with every other result.

Tasks: cardio_6h (primary target) and cardio_24h (context).

Run: conda run -n bench python clock_feature_shortcut.py
Outputs (this dir's parent, generalization/):
  clock_shortcut_results.csv        per arm x task x site: AUROC/AUPRC + bootstrap CI
  clock_shortcut_shap_ranking.csv   TreeSHAP mean|contrib| ranking of hours_since_icu_admission
                                     (and top 15 features) in the full MIMIC-trained cardio_6h model
  figures/clock_shortcut_external_gap.png
"""
from __future__ import annotations
import sys
from pathlib import Path

MGB_BENCH = Path(__file__).resolve().parents[3] / "pipeline"
sys.path.insert(0, str(MGB_BENCH))

import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import BENCH_ROOT, N_FOLDS, SEED
from probe_eval import load_grid, TASKS
from run_prism import ID_COLS, CARDIO_LEAK
import metrics

OUT_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLOCK_COL = "hours_since_icu_admission"
CARDIO_TASKS = ["cardio_6h", "cardio_24h"]
ARMS = {"full": None, "no_clock": CLOCK_COL}


def load_feats():
    feats, cols = {}, None
    for s in ("mgb", "mimic", "eicu"):
        p = BENCH_ROOT / "features" / "prism" / f"{s}.parquet"
        df = pl.read_parquet(p)
        c = [x for x in df.columns if x not in ID_COLS]
        cols = cols or c
        feats[s] = df.select(cols).to_numpy().astype(np.float32)
    return feats, cols


def fit_lgbm(cols, drop_extra, task, Xtr, ytr):
    drop = set(CARDIO_LEAK) if task.startswith("cardio") else set()
    if drop_extra:
        drop = drop | {drop_extra}
    idx = [i for i, c in enumerate(cols) if c not in drop]
    spw = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))
    clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, feature_fraction=0.8,
                              bagging_fraction=0.8, bagging_freq=1, scale_pos_weight=spw, n_jobs=16,
                              verbose=-1, random_state=42)
    clf.fit(Xtr[:, idx], ytr)
    return clf, idx


def run_arm(arm_name: str, drop_extra, feats, cols):
    g = {s: load_grid(s) for s in ("mgb", "mimic", "eicu")}
    for s in g:
        assert feats[s].shape[0] == g[s].height

    preds = {s: {} for s in g}
    shap_model = None
    for task in CARDIO_TASKS:
        y_mimic = g["mimic"][f"y_{task}"].to_numpy().astype(float)
        obs_mimic = ~np.isnan(y_mimic)
        subj_mimic = g["mimic"]["subject_id"].to_numpy()
        X_mimic = feats["mimic"]

        # ---- MIMIC OOF via GroupKFold(5), same seed convention as the rest of the benchmark
        from sklearn.model_selection import GroupKFold
        p_mimic = np.full(g["mimic"].height, np.nan)
        folds = np.full(obs_mimic.sum(), -1)
        idx_obs = np.where(obs_mimic)[0]
        for i, (_, te) in enumerate(GroupKFold(n_splits=N_FOLDS).split(
                np.zeros(len(idx_obs)), groups=subj_mimic[idx_obs])):
            folds[te] = i
        for f in range(N_FOLDS):
            tr_mask = np.zeros(g["mimic"].height, dtype=bool)
            te_mask = np.zeros(g["mimic"].height, dtype=bool)
            tr_mask[idx_obs[folds != f]] = True
            te_mask[idx_obs[folds == f]] = True
            if tr_mask.sum() == 0 or te_mask.sum() == 0 or len(np.unique(y_mimic[tr_mask])) < 2:
                continue
            clf, idx = fit_lgbm(cols, drop_extra, task, X_mimic[tr_mask], y_mimic[tr_mask].astype(int))
            p_mimic[te_mask] = clf.predict_proba(X_mimic[te_mask][:, idx])[:, 1]
        preds["mimic"][f"p_{task}"] = p_mimic

        # ---- fit on ALL sampled MIMIC rows -> score externally on MGB / eICU, no retraining
        clf_full, idx_full = fit_lgbm(cols, drop_extra, task, X_mimic[obs_mimic], y_mimic[obs_mimic].astype(int))
        if arm_name == "full" and task == "cardio_6h":
            shap_model, shap_idx = clf_full, idx_full
        for s in ("mgb", "eicu"):
            y_s = g[s][f"y_{task}"].to_numpy().astype(float)
            obs_s = ~np.isnan(y_s)
            p_s = np.full(g[s].height, np.nan)
            if obs_s.sum():
                p_s[obs_s] = clf_full.predict_proba(feats[s][obs_s][:, idx_full])[:, 1]
            preds[s][f"p_{task}"] = p_s
        print(f"  [{arm_name}] {task}: MIMIC OOF n={int(obs_mimic.sum())}, "
              f"external MGB/eICU scored (no retraining)")

    model_id = f"prism_mimic_trained_{arm_name}"
    for s in ("mgb", "mimic", "eicu"):
        out = g[s].select("subject_id", "stay_id", "prediction_time", "fold").with_columns(
            [pl.Series(k, v) for k, v in preds[s].items()])
        op = BENCH_ROOT / "preds" / model_id / f"{s}.parquet"
        op.parent.mkdir(parents=True, exist_ok=True)
        out.write_parquet(op)
    return model_id, (shap_model, shap_idx, cols) if shap_model is not None else None


def main():
    feats, cols = load_feats()
    results = []
    shap_info = None
    for arm_name, drop_extra in ARMS.items():
        model_id, info = run_arm(arm_name, drop_extra, feats, cols)
        if info is not None:
            shap_info = info
        for s in ("mgb", "mimic", "eicu"):
            df = metrics.evaluate(model_id, s).to_pandas()
            df.insert(0, "arm", arm_name)
            df.insert(1, "train_site", "mimic")
            results.append(df[df.task.isin(CARDIO_TASKS)])

    res = pd.concat(results, ignore_index=True)
    res.to_csv(OUT_DIR / "clock_shortcut_results.csv", index=False)
    print(f"wrote {OUT_DIR / 'clock_shortcut_results.csv'} ({len(res)} rows)")

    # ---- SHAP ranking of hours_since_icu_admission in the full-arm MIMIC cardio_6h model
    clf, idx, all_cols = shap_info
    used_cols = [all_cols[i] for i in idx]
    Xs = feats["mimic"][:, idx]
    rng = np.random.default_rng(SEED)
    n_sample = min(10000, Xs.shape[0])
    samp = rng.choice(Xs.shape[0], size=n_sample, replace=False)
    contrib = clf.booster_.predict(Xs[samp], pred_contrib=True)
    mabs = np.abs(contrib[:, :len(used_cols)]).mean(axis=0)
    imp = pd.Series(mabs, index=used_cols).sort_values(ascending=False)
    shap_df = imp.reset_index()
    shap_df.columns = ["feature", "mean_abs_shap"]
    shap_df["rank"] = np.arange(1, len(shap_df) + 1)
    shap_df.to_csv(OUT_DIR / "clock_shortcut_shap_ranking.csv", index=False)
    clock_rank = shap_df.loc[shap_df.feature == CLOCK_COL, "rank"]
    print(f"wrote {OUT_DIR / 'clock_shortcut_shap_ranking.csv'} ({len(shap_df)} features); "
          f"{CLOCK_COL} rank = {int(clock_rank.iloc[0]) if len(clock_rank) else 'N/A'} / {len(shap_df)}")

    # ---- figure: external-site AUROC, full vs no_clock, cardio_6h
    fig, ax = plt.subplots(figsize=(6, 4.5))
    d6 = res[res.task == "cardio_6h"]
    sites = ["mimic", "mgb", "eicu"]
    x = np.arange(len(sites))
    w = 0.35
    for i, arm in enumerate(["full", "no_clock"]):
        vals = [d6[(d6.arm == arm) & (d6.site == s)].auroc.iloc[0] if len(d6[(d6.arm == arm) & (d6.site == s)]) else np.nan for s in sites]
        ax.bar(x + (i - 0.5) * w, vals, width=w, label=arm)
    ax.set_xticks(x)
    ax.set_xticklabels([s.upper() for s in sites])
    ax.set_ylabel("AUROC")
    ax.set_title("Cardio 6h, MIMIC-trained: full vs. clock-feature-removed")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "clock_shortcut_external_gap.png", dpi=140)
    print(f"wrote {FIG_DIR / 'clock_shortcut_external_gap.png'}")


if __name__ == "__main__":
    main()
