#!/usr/bin/env python
"""Label-convention sensitivity analyses for the Frame C PRISM models (evaluation only).

The 72 boosters of run_prism.py are NOT refitted.  Their stored predictions on every sampled grid
row (preds/prism_allrows: MGB out-of-fold, MIMIC-IV and eICU-CRD from the full-MGB booster) are
re-scored against alternative labels or row sets:

  C1 baseline          the training label (labels_wide.parquet), rows with a non-null label.
  C2 death_censored    C1 minus cells where death_time <= t_k + h and no event was observed (y = 0).
  C2x death_censored_excl_inconsistent
                       C2, also dropping every stay whose death_time precedes its ICU outtime
                       (2,377 MGB stays; the count per site is in the stay table this script prints).
  C3 death_as_event    C1 rows; y = 1 if the label is 1 or death_time falls in (t_k, t_k + h].
  C4 observed_window   LABEL_CENSOR=observed labels (labels_wide_obscens.parquet): an event-free row
                       counts only when the whole window lies inside the ICU stay.
  C5 onset_only        C1 rows with no sub-score >= 2 for that organ at any earlier grid point of
                       the same stay.
  C6 resp_measured     respiratory tasks only: C1 rows where the sub-score at t_k and at every grid
                       point of the label window that lies in the stay was computed from a measured
                       PaO2 and a charted FiO2 (no SpO2-derived PaO2, no 21% default).
  C7 sepsis            C1 rows that pass the suspected-infection row filter (sepsis_rows.py `sepsis`).

Per (site, variant, task): at-risk n, positives, subjects, AUROC and AUPRC with a 1,000-replicate
subject-level percentile bootstrap (whole patients resampled, all their rows kept).  The bootstrap
is computed from per-subject multiplicities on scores sorted once, with ties grouped, so AUROC and
AUPRC match sklearn's roc_auc_score / average_precision_score on the expanded sample.

Also writes old-vs-new headline metrics: the stored predictions of an earlier BENCH_ROOT scored on
its own labels, next to C1.

Out: BENCH_ROOT/results/label_sensitivity/sensitivity_metrics.csv
     BENCH_ROOT/results/label_sensitivity/old_vs_new.csv        (with --old-root)
Run: python label_sensitivity.py [--old-root /data/nguyenha/bfm/mgb_bench] [--n-boot 1000] [--jobs 6]
"""
from __future__ import annotations
import argparse
import os
import numpy as np
import pandas as pd
import polars as pl
from joblib import Parallel, delayed
from common import BENCH_ROOT, ORGANS, HORIZONS_H, GRID_STEP_H, DYSFUNCTION_THRESHOLD as THR, SITES, SEED

VARIANTS = ["baseline", "death_censored", "death_censored_excl_inconsistent", "death_as_event",
            "observed_window", "onset_only", "resp_measured", "sepsis"]
CHUNK = int(os.environ.get("LS_CHUNK", "50"))      # bootstrap replicates per pass; lower it for full grids (memory)


def point(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    from sklearn.metrics import roc_auc_score, average_precision_score
    if len(y) == 0 or y.min() == y.max():
        return np.nan, np.nan
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p))


def boot(y: np.ndarray, p: np.ndarray, subj: np.ndarray, n_boot: int, seed: int) -> dict:
    """Subject-level bootstrap percentile CIs for AUROC and AUPRC."""
    nan = dict(auroc_lo=np.nan, auroc_hi=np.nan, auprc_lo=np.nan, auprc_hi=np.nan)
    if len(y) == 0 or y.min() == y.max():
        return nan
    order = np.argsort(-p, kind="stable")
    ys = y[order].astype(np.float32); ps = p[order]
    _, sidx = np.unique(subj[order], return_inverse=True); n_subj = sidx.max() + 1
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])          # first row of each tied-score group
    rng = np.random.default_rng(seed)
    au, ap = [], []
    for b0 in range(0, n_boot, CHUNK):
        nb = min(CHUNK, n_boot - b0)
        picks = rng.integers(0, n_subj, size=(nb, n_subj))
        cnt = np.zeros((nb, n_subj), dtype=np.float32)
        np.add.at(cnt, (np.repeat(np.arange(nb), n_subj), picks.ravel()), 1.0)
        w = cnt[:, sidx]                                             # replicate x row multiplicity
        P = np.add.reduceat(w * ys, starts, axis=1).astype(np.float64)       # positives per score group
        N = np.add.reduceat(w * (1 - ys), starts, axis=1).astype(np.float64)
        cP = np.cumsum(P, axis=1); cN = np.cumsum(N, axis=1)
        tp, tn = cP[:, -1], cN[:, -1]
        with np.errstate(divide="ignore", invalid="ignore"):
            auc = (N * (cP - P + 0.5 * P)).sum(axis=1) / (tp * tn)   # positives ranked above each negative, ties 1/2
            prec = np.where(cP + cN > 0, cP / (cP + cN), 0.0)
            apr = (P * prec).sum(axis=1) / tp
        bad = (tp == 0) | (tn == 0)
        auc[bad] = np.nan; apr[bad] = np.nan
        au.append(auc); ap.append(apr)
    au = np.concatenate(au); ap = np.concatenate(ap)
    return dict(auroc_lo=float(np.nanpercentile(au, 2.5)), auroc_hi=float(np.nanpercentile(au, 97.5)),
                auprc_lo=float(np.nanpercentile(ap, 2.5)), auprc_hi=float(np.nanpercentile(ap, 97.5)))


def site_frame(site: str) -> pd.DataFrame:
    """Sampled grid rows with everything the variants need."""
    keys = ["subject_id", "stay_id", "k"]
    lab = pl.read_parquet(BENCH_ROOT / "labels" / site / "labels_wide.parquet").filter(pl.col("sampled"))
    ycols = [f"y_{o}_{h}h" for o in ORGANS for h in HORIZONS_H]
    obs = pl.read_parquet(BENCH_ROOT / "labels" / site / "labels_wide_obscens.parquet").select(keys + [pl.col(c).alias("obs_" + c) for c in ycols])
    pr = pl.read_parquet(BENCH_ROOT / "preds" / "prism_allrows" / f"{site}.parquet").drop("fold")
    s = pl.read_parquet(BENCH_ROOT / "sofa" / site / "sofa6h.parquet").sort("stay_id", "k")
    nmax = max(HORIZONS_H) // GRID_STEP_H
    meas = pl.col("pao2").is_not_null() & pl.col("fio2_setting").is_not_null()
    ex = [pl.col(f"sofa_{o}").cum_max().forward_fill().shift(1).over("stay_id").alias(f"prevmax_{o}") for o in ORGANS]
    s = s.with_columns(ex + [meas.alias("m0")])
    # running "all measured" over the future grid points that exist in the stay (null beyond the stay end is ignored)
    acc = pl.col("m0")
    mcols = []
    for j in range(1, nmax + 1):
        acc = acc & pl.col("m0").shift(-j).over("stay_id").fill_null(True)
        mcols.append(acc.alias(f"resp_meas_{j * GRID_STEP_H}h"))
    s = s.with_columns(mcols).select(["stay_id", "k"] + [f"prevmax_{o}" for o in ORGANS] + [f"resp_meas_{h}h" for h in HORIZONS_H])
    icu = pl.read_parquet(BENCH_ROOT / "harmonized" / site / "icustays.parquet").select(
        "stay_id", "outtime", "death_time", inconsistent=(pl.col("death_time") < pl.col("outtime")).fill_null(False))
    sep = pl.read_parquet(BENCH_ROOT / "sepsis" / site / "rows.parquet").select("stay_id", "k", "sepsis")
    d = (lab.join(pr, on=["subject_id", "stay_id", "prediction_time"], how="left").join(obs, on=keys, how="left")
            .join(s, on=["stay_id", "k"], how="left").join(icu, on="stay_id", how="left").join(sep, on=["stay_id", "k"], how="left"))
    assert d.height == lab.height
    return d.to_pandas()


def variant_rows(d: pd.DataFrame, organ: str, h: int, variant: str):
    """(y, mask) for one task under one variant; None when the variant does not apply."""
    t = f"{organ}_{h}h"
    y = d[f"y_{t}"].to_numpy(dtype=float); base = ~np.isnan(y)
    end = d["prediction_time"] + pd.Timedelta(hours=h)
    dt = d["death_time"]
    died_by_end = (dt.notna() & (dt <= end)).to_numpy()
    if variant == "baseline":
        return y, base
    if variant == "death_censored":
        return y, base & ~(died_by_end & (y == 0))
    if variant == "death_censored_excl_inconsistent":
        return y, base & ~(died_by_end & (y == 0)) & ~d["inconsistent"].to_numpy()
    if variant == "death_as_event":
        died_in = (dt.notna() & (dt > d["prediction_time"]) & (dt <= end)).to_numpy()
        return np.where(base, np.maximum(np.nan_to_num(y), died_in.astype(float)), np.nan), base
    if variant == "observed_window":
        yo = d[f"obs_y_{t}"].to_numpy(dtype=float)
        return yo, ~np.isnan(yo)
    if variant == "onset_only":
        pm = d[f"prevmax_{organ}"].to_numpy(dtype=float)
        return y, base & ~(pm >= THR)
    if variant == "resp_measured":
        if organ != "resp":
            return None
        return y, base & d[f"resp_meas_{h}h"].fillna(False).to_numpy(dtype=bool)
    if variant == "sepsis":
        return y, base & d["sepsis"].fillna(False).to_numpy(dtype=bool)
    raise ValueError(variant)


def one(site, variant, organ, h, y, p, subj, n_boot, seed):
    ok = ~np.isnan(p)
    y, p, subj = y[ok].astype(int), p[ok], subj[ok]
    au, ap = point(y, p)
    row = dict(site=site, variant=variant, organ=organ, horizon_h=h, n=len(y), n_pos=int(y.sum()),
               n_subjects=int(len(np.unique(subj))), prevalence=float(y.mean()) if len(y) else np.nan, auroc=au, auprc=ap)
    row.update(boot(y, p, subj, n_boot, seed))
    return row


def old_vs_new(old_root: str) -> pd.DataFrame:
    rows = []
    for site in SITES:
        for tag, root, model in (("old", old_root, "prism"), ("new", str(BENCH_ROOT), "prism")):
            lab = pl.read_parquet(f"{root}/labels/{site}/labels_wide.parquet").filter(pl.col("sampled"))
            pr = pl.read_parquet(f"{root}/preds/{model}/{site}.parquet").drop("fold")
            d = lab.join(pr, on=["subject_id", "stay_id", "prediction_time"], how="inner").to_pandas()
            for o in ORGANS:
                for h in HORIZONS_H:
                    y = d[f"y_{o}_{h}h"].to_numpy(dtype=float); p = d[f"p_{o}_{h}h"].to_numpy(dtype=float); m = ~np.isnan(y) & ~np.isnan(p)
                    au, ap = point(y[m].astype(int), p[m])
                    rows.append(dict(site=site, version=tag, organ=o, horizon_h=h, n=int(m.sum()), n_pos=int(y[m].sum()),
                                     n_subjects=int(d.loc[m, "subject_id"].nunique()), prevalence=float(y[m].mean()), auroc=au, auprc=ap))
    df = pd.DataFrame(rows)
    w = df.pivot_table(index=["site", "organ", "horizon_h"], columns="version", values=["n", "n_pos", "prevalence", "auroc", "auprc"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index()
    w["d_auroc"] = w["auroc_new"] - w["auroc_old"]; w["d_auprc"] = w["auprc_new"] - w["auprc_old"]
    return w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-root"); ap.add_argument("--n-boot", type=int, default=1000); ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    out = BENCH_ROOT / "results" / "label_sensitivity"; out.mkdir(parents=True, exist_ok=True)
    jobs, stays = [], []
    for site in SITES:
        d = site_frame(site)
        subj = d["subject_id"].to_numpy()
        st = d.drop_duplicates("stay_id")
        stays.append(dict(site=site, sampled_rows=len(d), sampled_stays=len(st), stays_with_death_time=int(st["death_time"].notna().sum()),
                          stays_death_before_outtime=int(st["inconsistent"].sum()), rows_in_those_stays=int(d["inconsistent"].sum()),
                          sepsis_rows=int(d["sepsis"].fillna(False).sum())))
        for vi, variant in enumerate(VARIANTS):
            for oi, organ in enumerate(ORGANS):
                for h in HORIZONS_H:
                    r = variant_rows(d, organ, h, variant)
                    if r is None:
                        continue
                    y, m = r
                    p = d[f"p_{organ}_{h}h"].to_numpy(dtype=float)
                    jobs.append(delayed(one)(site, variant, organ, h, y[m], p[m], subj[m], a.n_boot, SEED + 1000 * oi + h))
    print(pd.DataFrame(stays).to_string(index=False), flush=True)
    pd.DataFrame(stays).to_csv(out / "stay_counts.csv", index=False)
    res = pd.DataFrame(Parallel(n_jobs=a.jobs, backend="loky", verbose=1)(jobs))
    res.to_csv(out / "sensitivity_metrics.csv", index=False, float_format="%.6f")
    summ = res.groupby(["variant", "site", "horizon_h"], sort=False)[["auroc", "auprc"]].mean().round(3).unstack("horizon_h")
    print(summ["auroc"][[6, 24, 72]].to_string())
    if a.old_root:
        w = old_vs_new(a.old_root)
        w.to_csv(out / "old_vs_new.csv", index=False, float_format="%.6f")
        print(w.groupby(["site", "horizon_h"])[["auroc_old", "auroc_new", "d_auroc"]].mean().round(3).unstack("site").loc[[6, 24, 72]].to_string())


if __name__ == "__main__":
    main()
