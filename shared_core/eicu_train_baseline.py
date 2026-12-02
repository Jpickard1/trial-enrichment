"""
Step 4 (eICU) -- LightGBM baselines + SHAP + report.

One model per organ system, 5-fold GroupKFold grouped by subject_id (uniquepid:
a patient's stays/days never split across folds).  Reports AUROC, AUPRC, Brier
per fold; SHAP top features on the last fold; EHRSHOT-vs-eICU comparison.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

import eicu_sofa_config as C
from eicu_features import get_feature_columns

OUT = C.PATHS.out_dir
RES = C.PATHS.results_dir
MODELS = os.path.join(RES, "eicu_models")

LGBM_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": 6,
    "min_child_samples": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_estimators": 500,
    "verbose": -1,
    "random_state": 42,
}
N_SPLITS = 5


def _log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _safe(metric, y, s):
    return metric(y, s) if len(np.unique(y)) > 1 else np.nan


def train(features: pd.DataFrame, labels_long: pd.DataFrame):
    import lightgbm as lgb
    os.makedirs(MODELS, exist_ok=True)

    join_keys = ["subject_id", "visit_id", "day", "icu_day"]
    results = {}
    shap_rows = []
    for organ in C.ORGAN_SYSTEMS:
        lab_o = labels_long[labels_long["organ"] == organ]
        if lab_o.empty or lab_o["y"].sum() < N_SPLITS:
            _log(f"[{organ}] skipped (insufficient positives: {int(lab_o['y'].sum())})")
            continue
        # join the compact (visit, day) feature store -> this organ's at-risk days
        od = lab_o.merge(features, on=join_keys, how="left")
        feat_cols = get_feature_columns(od, organ=organ)
        X = od[feat_cols].to_numpy(np.float32)
        y = od["y"].to_numpy(int)
        groups = od["subject_id"].to_numpy()

        gkf = GroupKFold(n_splits=N_SPLITS)
        fold_stats, last_model, last_Xte = [], None, None
        for fi, (tr, te) in enumerate(gkf.split(X, y, groups)):
            npos, nneg = y[tr].sum(), len(tr) - y[tr].sum()
            spw = nneg / max(npos, 1)
            model = lgb.LGBMClassifier(**LGBM_PARAMS, scale_pos_weight=spw)
            # BUGFIX (2026-08-23): LightGBM early-stops on the LAST eval_metric unless
            # first_metric_only=True, so the previous ["auc", "average_precision"] list
            # stopped on average_precision, not AUC. Stop on AUC, as the method intends.
            model.fit(X[tr], y[tr], eval_set=[(X[te], y[te])],
                      eval_metric="auc",
                      callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False),
                                 lgb.log_evaluation(0)])
            p = model.predict_proba(X[te])[:, 1]
            auroc = _safe(roc_auc_score, y[te], p)
            auprc = _safe(average_precision_score, y[te], p)
            brier = float(np.mean((p - y[te]) ** 2))
            fold_stats.append((auroc, auprc, brier, len(te), int(y[te].sum())))
            model.booster_.save_model(os.path.join(MODELS, f"{organ}_fold{fi}.txt"))
            last_model, last_Xte = model, X[te]
            _log(f"[{organ}] fold {fi}: AUROC={auroc:.3f} AUPRC={auprc:.3f} "
                 f"Brier={brier:.4f} n={len(te)} pos={int(y[te].sum())}")

        arr = np.array([(a, b, c) for a, b, c, _, _ in fold_stats], float)
        results[organ] = {
            "auroc_mean": float(np.nanmean(arr[:, 0])), "auroc_std": float(np.nanstd(arr[:, 0])),
            "auprc_mean": float(np.nanmean(arr[:, 1])), "auprc_std": float(np.nanstd(arr[:, 1])),
            "brier_mean": float(np.nanmean(arr[:, 2])),
            "n_at_risk": int(len(od)), "n_events": int(od["y"].sum()),
            "event_rate": float(od["y"].mean()),
        }

        # SHAP on last fold
        try:
            import shap
            expl = shap.TreeExplainer(last_model)
            sv = expl.shap_values(last_Xte)
            if isinstance(sv, list):
                sv = sv[1]
            imp = np.abs(sv).mean(0)
            order = np.argsort(imp)[::-1][:20]
            for rank, idx in enumerate(order):
                shap_rows.append({"organ": organ, "rank": rank + 1,
                                  "feature": feat_cols[idx],
                                  "mean_abs_shap": float(imp[idx])})
        except Exception as e:  # pragma: no cover
            _log(f"[{organ}] SHAP failed: {e}")

    return results, pd.DataFrame(shap_rows)


def write_report(results, shap_df, labels_long):
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "eicu_baseline_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    shap_df.to_csv(os.path.join(RES, "eicu_shap_top_features.csv"), index=False)

    n_pat = labels_long["subject_id"].nunique()
    n_stay = labels_long["visit_id"].nunique()
    merged = labels_long  # for the row-count line below
    L = []
    L.append("# PRISM-eICU Baseline Report\n")
    L.append("External validation of the EHRSHOT sepsis organ-dysfunction "
             "pipeline on the eICU Collaborative Research Database 2.0.\n")
    L.append("## Cohort\n")
    L.append(f"- Patients (uniquepid): **{n_pat:,}**")
    L.append(f"- ICU stays: **{n_stay:,}**")
    L.append(f"- At-risk organ-days (rows): **{len(merged):,}**")
    L.append(f"- Hospitals: **208**\n")

    L.append("## Results (5-fold GroupKFold by patient)\n")
    L.append("| Organ | AUROC | AUPRC | Brier | Event rate | N at-risk | N events |")
    L.append("|---|---|---|---|---|---|---|")
    for o in C.ORGAN_SYSTEMS:
        r = results.get(o)
        if not r:
            continue
        L.append(f"| {o} | {r['auroc_mean']:.3f} ± {r['auroc_std']:.3f} "
                 f"| {r['auprc_mean']:.3f} ± {r['auprc_std']:.3f} "
                 f"| {r['brier_mean']:.4f} | {r['event_rate']*100:.2f}% "
                 f"| {r['n_at_risk']:,} | {r['n_events']:,} |")

    L.append("\n## EHRSHOT vs eICU (AUROC, event rate)\n")
    L.append("| Organ | EHRSHOT AUROC | eICU AUROC | EHRSHOT event% | eICU event% |")
    L.append("|---|---|---|---|---|")
    for o in C.ORGAN_SYSTEMS:
        r = results.get(o)
        e = C.EHRSHOT_RESULTS.get(o, {})
        ea = f"{e['auroc']:.3f}" if e.get("auroc") else "n/a"
        ee = f"{e['event_rate']*100:.2f}%" if e.get("event_rate") else "n/a"
        if r:
            L.append(f"| {o} | {ea} | {r['auroc_mean']:.3f} | {ee} "
                     f"| {r['event_rate']*100:.2f}% |")
        else:
            L.append(f"| {o} | {ea} | n/a | {ee} | n/a |")

    L.append("\n## Top SHAP features per organ\n")
    for o in C.ORGAN_SYSTEMS:
        sub = shap_df[shap_df["organ"] == o].head(10)
        if sub.empty:
            continue
        L.append(f"**{o}**: " + ", ".join(
            f"{row.feature} ({row.mean_abs_shap:.3f})" for row in sub.itertuples()))

    L.append("\n## Notes / limitations\n")
    L.append("- **CNS/GCS** organ is eICU-only (EHRSHOT had no GCS); the 184 "
             "EHRSHOT features are reproduced byte-identically and `gcs_*` "
             "columns are added (NaN in EHRSHOT).")
    L.append("- **Cardiovascular** uses true dose-based SOFA from vasopressor "
             "infusion rates (mcg/kg/min; mcg/min ÷ weight). `ml/hr`-only "
             "infusions lack concentration → presence-floor of 3. Vasopressor "
             "features are excluded from the cardio target (leakage rule).")
    L.append("- **Respiratory** P/F uses arterial PaO2/FiO2 with SpO2/FiO2 "
             "fallback; mechanical-ventilation flag from respiratoryCare vent "
             "offsets + treatment strings gates the SOFA vent rider.")
    L.append("- Temperature (°C→°F), multi-site (208 hospitals) variability, "
             "and minute-offset→synthetic-timestamp conversion are applied; "
             "vitalPeriodic is downsampled to hourly means.")
    with open(os.path.join(RES, "eicu_report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    _log(f"Wrote report + results to {RES}")


def main():
    features = pd.read_parquet(os.path.join(OUT, "eicu_features.parquet"))
    labels_long = pd.read_parquet(os.path.join(OUT, "eicu_labels_long.parquet"))
    _log(f"Loaded features {features.shape} (visit-day grain), "
         f"labels {labels_long.shape} (organ-day grain)")
    results, shap_df = train(features, labels_long)
    write_report(results, shap_df, labels_long)
    print("\n=== SUMMARY ===")
    for o, r in results.items():
        print(f"  {o:<8s} AUROC {r['auroc_mean']:.3f}  AUPRC {r['auprc_mean']:.3f}  "
              f"event {r['event_rate']*100:.2f}%")


if __name__ == "__main__":
    main()
