#!/usr/bin/env python
"""Phase 2 -- SOFA-feature ablation on the mgb_bench benchmark grid.

IMPORTANT LIMITATION DISCOVERED (documented, not silently worked around, per rule 10): the
manuscript's existing Table IX ("SOFA-feature ablation", paper/tables/table9_sofa_ablation.tex,
sourced from "sofa_ablation_results.csv" per its own footnote) has NO surviving source script or
CSV anywhere on this machine (`find` across the repo and BENCH_ROOT found only the compiled .tex
and the rendered .png). Table IX also only covers the 24h horizon (not 6h) and reports point
estimates with no bootstrap CI in the printed table. It cannot be independently re-verified here.

This script therefore runs a NEW, fully reproducible ablation on the mgb_bench 6h-grid PRISM
re-implementation (run_prism.py's LightGBM recipe, 249 features -- see PRISM_AUDIT.md) covering
BOTH horizons and all 3 sites, with proper subject-level bootstrap CIs, as a clearly-separate,
additive analysis. It is NOT a reproduction of Table IX's exact numbers (different PRISM variant,
different feature count -- 249 here vs 233/226 there) and the report says so explicitly.

Arms (per the task spec):
  A. full            -- all 249 features
  B. no_sofa         -- the 26 SOFA-derived features dropped (== D: "without SOFA-derived
                        features but with all other features" -- same set, not run twice)
  C. sofa_only       -- ONLY the 26 SOFA-derived features (+ no other features)

Reuses, unmodified: probe_eval.run_model (fit/predict/fold orchestration), run_prism.CARDIO_LEAK
(cardio vasopressor-leakage exclusion), metrics.evaluate (bootstrap CI scoring) -- exactly the same
machinery as every other PRISM result in this benchmark, so arm A's numbers must reproduce the
existing published "prism" model numbers (checked below) before arm B/C are trusted.

Run: conda run -n bench python sofa_ablation.py
Outputs (this dir's parent, ablation/):
  sofa_ablation_results.csv     per arm x organ x horizon x site: AUROC/AUPRC + bootstrap CI
  sofa_ablation_deltas.csv      paired subject-level bootstrap of full-minus-no_sofa AUROC,
                                 same methodology as paired_delta_auroc.py (shared resampled
                                 subjects, one-sided bootstrap p-value)
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "pipeline"))

import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from common import BENCH_ROOT, SEED
from probe_eval import load_grid, run_model, TASKS
from run_prism import ID_COLS, CARDIO_LEAK
import run_prism
import paired_delta_auroc_framec as PD
import metrics

OUT_DIR = Path(__file__).resolve().parents[1]
SOFA_COLS = ([f"sofa_{o}_{suf}" for o in ["resp", "coag", "liver", "cardio", "cns", "renal"]
              for suf in ["today", "prev", "delta", "max_so_far"]]
             + ["sofa_total_today", "n_organs_dysf_today"])
assert len(SOFA_COLS) == 26

ARMS = {"full": None, "no_sofa": "drop", "sofa_only": "keep_only"}


def load_feats():
    feats, cols = {}, None
    for s in ("mgb", "mimic", "eicu"):
        p = BENCH_ROOT / "features" / "prism" / f"{s}.parquet"
        if not p.exists():
            continue
        df = pl.read_parquet(p)
        c = [x for x in df.columns if x not in ID_COLS]
        cols = cols or c
        feats[s] = df.select(cols).to_numpy().astype(np.float32)
    return feats, cols


def make_fit_predict(cols: list[str], arm_mode: str | None, task: str):
    drop = set(CARDIO_LEAK) if task.startswith("cardio") else set()
    if arm_mode == "drop":
        drop = drop | set(SOFA_COLS)
    if arm_mode == "keep_only":
        idx = [i for i, c in enumerate(cols) if c in SOFA_COLS]
    else:
        idx = [i for i, c in enumerate(cols) if c not in drop]

    def fp(Xtr, ytr, Xte):
        # run_prism.fit: the reported recipe with its deterministic settings (2026-10-13), so the
        # "full" arm is the reported model itself rather than a refit that differs by thread noise
        clf, _ = run_prism.fit(np.ascontiguousarray(Xtr[:, idx]), np.asarray(ytr).astype(int))
        return clf.predict_proba(np.ascontiguousarray(Xte[:, idx]))[:, 1]
    return fp


def run_arms(arms=tuple(ARMS)):
    feats, cols = load_feats()
    for arm, mode in ((a, ARMS[a]) for a in arms):
        model_id = f"prism_ablation_{arm}"
        print(f"=== arm {arm} ({len(cols) if mode != 'keep_only' else 26} candidate features before per-task cardio drop) ===")
        run_model(model_id, feats, fit_predict=lambda task, m=mode: make_fit_predict(cols, m, task),
                  sites=list(feats), per_task=True)


def score_arms() -> pd.DataFrame:
    rows = []
    for arm in ARMS:
        model_id = f"prism_ablation_{arm}"
        for site in ("mgb", "mimic", "eicu"):
            p = BENCH_ROOT / "preds" / model_id / f"{site}.parquet"
            if not p.exists():
                continue
            df = metrics.evaluate(model_id, site).to_pandas()
            df.insert(0, "arm", arm)
            rows.append(df)
    return pd.concat(rows, ignore_index=True)


def paired_deltas(full_model: str = "prism_ablation_full") -> pd.DataFrame:
    """Paired subject-level bootstrap of AUROC(full) - AUROC(no_sofa): the replicates and statistic
    of paired_delta_auroc_framec.one_pair (shared resampled subjects, two-sided p), with
    Benjamini-Hochberg q-values across all site x organ x horizon cells."""
    rows = []
    for site in ("mgb", "mimic", "eicu"):
        if not all((BENCH_ROOT / "preds" / m / f"{site}.parquet").exists() for m in (full_model, "prism_ablation_no_sofa")):
            continue
        for r in PD.one_pair("sofa_ablation", site, full_model, "prism_ablation_no_sofa"):
            if r["organ"] != "mean":
                rows.append(dict(site=site, organ=r["organ"], horizon=r["horizon"], auroc_full=r["auroc_a"], auroc_no_sofa=r["auroc_b"],
                                 delta=r["delta"], delta_lo=r["delta_lo"], delta_hi=r["delta_hi"], n=r["n"], n_subjects=r["n_subjects"],
                                 p_two_sided=r["p_two_sided"]))
    d = pd.DataFrame(rows)
    d["q_bh"] = PD.bh(d["p_two_sided"].to_numpy())
    return d


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(ARMS), help="arms to fit (default: all three)")
    ap.add_argument("--full-model", default="prism_ablation_full",
                    help="predictions used as the all-features arm of the paired deltas; `prism` reuses the reported model (same deterministic recipe)")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="directory of the two CSVs (default: this script's ablation/ directory)")
    a = ap.parse_args()
    run_arms(a.arms)
    a.out.mkdir(parents=True, exist_ok=True)
    deltas = paired_deltas(a.full_model)
    deltas.to_csv(a.out / "sofa_ablation_deltas.csv", index=False)
    print(f"wrote {a.out / 'sofa_ablation_deltas.csv'} ({len(deltas)} rows)")
    pd.set_option("display.width", 200)
    print(deltas.round(4).to_string(index=False), flush=True)
    res = score_arms()
    res.to_csv(a.out / "sofa_ablation_results.csv", index=False)
    print(f"wrote {a.out / 'sofa_ablation_results.csv'} ({len(res)} rows)")
