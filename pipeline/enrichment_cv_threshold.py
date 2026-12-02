#!/usr/bin/env python
"""Matched-sensitivity enrollment at MGB with the threshold chosen out of fold.

enrichment_framec_v2.py places PRISM's matched-sensitivity threshold on the same stays it is then
scored on, so the operating point uses the evaluation outcomes.  Here the threshold is chosen
without them: for each of the stored subject-grouped folds f,
  1. the comparator's stay-level sensitivity is measured on the stays of the other folds,
  2. PRISM's threshold is the highest one reaching that sensitivity on those same stays
     (enrichment_framec_v2.match, exhaustive scan of the stay-level curve),
  3. that threshold enrols the stays of fold f.
The held-out enrollments of the five folds are pooled and scored exactly like every other rule
(first-crossing enrollment, true positive = failure within the horizon of the enrolling point),
against the comparator on all stays.  Scores are the cross-fitted isotonic-calibrated ones used
throughout ("oof" arm).  Folds are grouped by subject, so every stay sits in exactly one fold.

Out: BENCH_ROOT/results/enrichment_framec_v2_cvthr.csv (one row per organ x comparator, plus the
     in-sample matched row from the same run for side-by-side comparison)
Run: BENCH_ROOT=/data/nguyenha/bfm/mgb_bench_v2_full python enrichment_cv_threshold.py [--horizon 24] [--model lab_baseline]
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import polars as pl
from common import BENCH_ROOT, ORGANS, N_FOLDS
from enrichment_framec import load, onset_k, calibrate, stay_table, summarise, boot, LABEL
from enrichment_framec_v2 import KEEP, fold_ci, prism_curve, match


def matched_thr(sub, p, onset, flag_c) -> tuple[float, bool]:
    """Highest PRISM threshold reaching the comparator's sensitivity on these rows' stays."""
    r_c = summarise(stay_table(sub, flag_c, onset))
    rule, thr, hit = match(prism_curve(sub, p, onset), r_c)[0]
    assert rule.endswith("sensitivity)")
    return thr, hit


def run(horizon: int, model: str = "prism") -> None:
    site, rows = "mgb", []
    aux = pl.read_parquet(BENCH_ROOT / "sofa" / site / "aux_flags.parquet").select("stay_id", "k", "kdigo").to_pandas()
    d = load(site, model, horizon).merge(aux, on=["stay_id", "k"], how="left")
    for organ in ORGANS:
        y_col, p_col = f"y_{organ}_{horizon}h", f"p_{organ}_{horizon}h"
        sub = d[d[y_col].notna() & d[p_col].notna()].copy().rename(columns={y_col: "y"}).reset_index(drop=True)
        sub["y"] = sub["y"].astype(int)
        fold = sub["fold"].to_numpy()
        assert sub.groupby("stay_id")["fold"].nunique().max() == 1, "a stay spans two folds"
        p = calibrate(sub[p_col].to_numpy(float), sub["y"].to_numpy(), fold)
        onset = onset_k(d, organ)
        base = dict(site=site, organ=organ, organ_label=LABEL[organ], horizon_h=horizon, model=model)

        rules = {"SOFA>=2": sub["sofa_total"].fillna(0).to_numpy() >= 2, "qSOFA>=2": sub["qsofa"].fillna(0).to_numpy() >= 2,
                 "subscore=1": sub[f"sofa_{organ}"].to_numpy() == 1}
        if organ == "renal":
            rules["KDIGO creatinine"] = sub["kdigo"].fillna(False).to_numpy(bool)
        for name, flag_c in rules.items():
            st_c = stay_table(sub, flag_c, onset); r_c = summarise(st_c)
            if not r_c["n_flagged"] or not np.isfinite(r_c["recall"]) or r_c["recall"] == 0:
                continue
            # out-of-fold threshold: chosen on the other folds, applied to the held-out fold
            flag_p, thrs, hits = np.zeros(len(sub), bool), [], []
            for f in range(N_FOLDS):
                te = fold == f; tr = ~te
                thr, hit = matched_thr(sub[tr], p[tr], onset, flag_c[tr])
                flag_p[te] = p[te] >= thr; thrs.append(thr); hits.append(hit)
            # in-sample threshold (the published operating point), same run, for comparison
            thr_in, hit_in = matched_thr(sub, p, onset, flag_c)
            for rule, flag, thr, hit in [("PRISM (CV-matched sensitivity)", flag_p, float(np.mean(thrs)), all(hits)),
                                         ("PRISM (matched sensitivity)", p >= thr_in, thr_in, hit_in)]:
                st = stay_table(sub, flag, onset); r = summarise(st)
                lo, hi = fold_ci(st, st_c) if r["n_flagged"] else (np.nan, np.nan)
                rows.append({**base, "arm": "oof", "rule": rule, "comparator": name, "threshold": thr, "attained": hit,
                             "thr_fold_min": min(thrs) if rule.startswith("PRISM (CV") else np.nan,
                             "thr_fold_max": max(thrs) if rule.startswith("PRISM (CV") else np.nan,
                             **{k: r[k] for k in KEEP}, **boot(st, keys=("precision", "recall")),
                             "comp_precision": r_c["precision"], "comp_recall": r_c["recall"], "comp_n_flagged": r_c["n_flagged"],
                             "fold": r["precision"] / r_c["precision"] if r_c["precision"] else np.nan, "fold_lo": lo, "fold_hi": hi,
                             "recall_ratio": r["recall"] / r_c["recall"]})
                print(f"[{organ}] {rule:31s} vs {name:16s} prec={r['precision']:.3f} rec={r['recall']:.3f} "
                      f"fold={rows[-1]['fold']:.2f} [{lo:.2f},{hi:.2f}] | comparator prec={r_c['precision']:.3f} rec={r_c['recall']:.3f}", flush=True)
    tag = ("" if model == "prism" else "_" + model) + ("" if horizon == 24 else f"_h{horizon}")
    out = BENCH_ROOT / "results" / f"enrichment_framec_v2_cvthr{tag}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--horizon", type=int, default=24); ap.add_argument("--model", default="prism")
    a = ap.parse_args(); run(a.horizon, a.model)
