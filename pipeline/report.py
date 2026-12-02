"""Aggregate per-model metrics -> the three deliverables:
  results/fm_benchmark_mgb_trained.csv              AUROC summary (Table VI replacement)
  results/fm_benchmark_mgb_trained_full_metrics.csv all metrics with 95% bootstrap CIs
  results/fig_fm_benchmark_mgb.pdf                  grouped bars: PRISM vs FMs by organ, 6h / 24h panels (MGB)
and prints the summary table (model, mean AUROC 6h, mean AUROC 24h, beats PRISM on any task).
Usage: python report.py [--site mgb]  (runs metrics for every preds/<model>/<site>.parquet that lacks a results file)
"""
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
from common import BENCH_ROOT, ORGANS, SITES, HORIZONS_H

MODEL_LABEL = {"prism_features_lgbm": "PRISM", "prism_features_lr": "PRISM-features-LR",
               "prism_real": "PRISM (native-frame model, transferred target)", "prism": "PRISM (6h re-impl.)", "bag_of_codes": "Bag-of-codes LR", "medstab": "MEDS-Tab (XGBoost)", "ethos": "ETHOS",
               "cehrgpt": "CEHR-GPT", "cehrbert": "CEHR-BERT", "delphi": "Delphi-2M", "genhpf": "GenHPF"}
ORDER = ["prism_features_lgbm", "prism_features_lr", "prism_real", "prism", "bag_of_codes", "medstab", "ethos", "cehrgpt", "cehrbert", "delphi", "genhpf"]


def ensure_metrics():
    res = BENCH_ROOT / "results" / "per_model"; res.mkdir(parents=True, exist_ok=True)
    for p in sorted((BENCH_ROOT / "preds").glob("*/*.parquet")):
        model, site = p.parent.name, p.stem
        out = res / f"{model}__{site}.csv"
        if not out.exists() or out.stat().st_mtime < p.stat().st_mtime:
            print(f"[metrics] {model}/{site}", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).parent / "metrics.py"), model, site], check=True)
    return pd.concat([pd.read_csv(f) for f in res.glob("*.csv")], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--site", default="mgb"); a = ap.parse_args()
    df = ensure_metrics()
    df["model_label"] = df["model"].map(MODEL_LABEL).fillna(df["model"])
    df["model_rank"] = df["model"].map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    df = df.sort_values(["site", "model_rank", "organ", "horizon"])
    out = BENCH_ROOT / "results"
    cols = ["model", "model_label", "site", "task", "organ", "horizon", "n", "n_subjects", "n_pos", "prevalence",
            "auroc", "auroc_lo", "auroc_hi", "auprc", "auprc_lo", "auprc_hi", "sens", "sens_lo", "sens_hi",
            "spec", "spec_lo", "spec_hi", "brier", "brier_lo", "brier_hi", "youden_thr"]
    df[cols].to_csv(out / "fm_benchmark_mgb_trained_full_metrics.csv", index=False)
    summ = df.pivot_table(index=["site", "model_label", "model_rank"], columns="task", values="auroc").reset_index().sort_values(["site", "model_rank"]).drop(columns="model_rank")
    # One mean column per horizon. Matching on the organ prefix rather than a bare "_<h>h"
    # suffix, because "cardio_36h" would otherwise be swept up by a naive "6h" test.
    for h in HORIZONS_H:
        task_cols = [f"{o}_{h}h" for o in ORGANS if f"{o}_{h}h" in summ.columns]
        if task_cols:
            summ[f"mean_auroc_{h}h"] = summ[task_cols].mean(axis=1)
    summ.to_csv(out / "fm_benchmark_mgb_trained.csv", index=False)
    # ---- summary table + beats-PRISM flag
    print("\n=== Summary (AUROC) ===")
    for site in [s for s in SITES if s in set(df["site"])]:
        d = df[df.site == site]; pr = d[d.model == "prism_features_lgbm"].set_index("task")["auroc"]
        ntask = len(ORGANS) * len(HORIZONS_H)
        print(f"\n[{site}]  {'model':22s} {'mean AUROC 6h':>14s} {'mean AUROC 24h':>15s}  beats PRISM on any of {ntask} tasks?")
        for m in [m for m in ORDER if m in set(d.model)] + sorted(set(d.model) - set(ORDER)):
            dm = d[d.model == m].set_index("task")["auroc"]
            a6 = dm[[f"{o}_6h" for o in ORGANS if f"{o}_6h" in dm.index]].mean()
            a24 = dm[[f"{o}_24h" for o in ORGANS if f"{o}_24h" in dm.index]].mean()
            beats = [t for t in dm.index if t in pr.index and dm[t] > pr[t]] if m != "prism_features_lgbm" else []
            flag = "—" if m == "prism_features_lgbm" else (f"yes ({len(beats)}: {', '.join(beats)})" if beats else "no")
            print(f"      {MODEL_LABEL.get(m, m):22s} {a6:14.3f} {a24:15.3f}  {flag}")
    # ---- figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    d = df[(df.site == a.site) & (~df.model.isin(["prism", "prism_real", "prism_features_lr"]))]
    models = [m for m in ORDER if m in set(d.model)] + sorted(set(d.model) - set(ORDER))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    palette = plt.get_cmap("tab10")
    for ax, h in zip(axes, ["6h", "24h"]):   # headline panels only; see the horizon-curve figure for all 12
        w = 0.8 / max(1, len(models)); x = np.arange(len(ORGANS))
        for i, m in enumerate(models):
            dm = d[(d.model == m) & (d.horizon == h)].set_index("organ").reindex(ORGANS)
            y = dm["auroc"].values; lo = y - dm["auroc_lo"].values; hi = dm["auroc_hi"].values - y
            ax.bar(x + (i - (len(models) - 1) / 2) * w, y, w, yerr=[np.nan_to_num(lo), np.nan_to_num(hi)], capsize=2,
                   label=MODEL_LABEL.get(m, m), color=palette(i), edgecolor="black", linewidth=0.4)
        ax.set_xticks(x); ax.set_xticklabels([o.upper() for o in ORGANS]); ax.set_ylim(0.4, 1.0); ax.axhline(0.5, color="gray", lw=0.6, ls="--")
        ax.set_title(f"Organ-failure onset within {h} — {a.site.upper()} (out-of-fold, GroupKFold-5)"); ax.set_ylabel("AUROC (95% subject-bootstrap CI)")
    axes[1].legend(loc="lower right", fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(out / "fig_fm_benchmark_mgb.pdf"); fig.savefig(out / "fig_fm_benchmark_mgb.png", dpi=150)
    print(f"\nwrote {out/'fm_benchmark_mgb_trained.csv'}, {out/'fm_benchmark_mgb_trained_full_metrics.csv'}, {out/'fig_fm_benchmark_mgb.pdf'}")


if __name__ == "__main__":
    main()
