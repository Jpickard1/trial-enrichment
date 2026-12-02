"""Metrics for the organ-failure benchmark with subject-level bootstrap CIs.

Per (model, site, task): AUROC, AUPRC, sensitivity & specificity at the Youden-optimal threshold,
Brier score; each with a 1000x subject-level bootstrap 95% CI (resample subjects with replacement,
keep all their rows).  The Youden threshold is re-estimated inside each bootstrap replicate.
"""
from __future__ import annotations
import os
import numpy as np
import polars as pl
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, brier_score_loss
from common import BENCH_ROOT, SEED
from probe_eval import TASKS

N_BOOT = 1000


def _point(y, p):
    if len(np.unique(y)) < 2:
        return dict(auroc=np.nan, auprc=np.nan, sens=np.nan, spec=np.nan, brier=np.nan, thr=np.nan)
    fpr, tpr, thr = roc_curve(y, p)
    j = np.argmax(tpr - fpr)
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p),
                sens=float(tpr[j]), spec=float(1 - fpr[j]), brier=brier_score_loss(y, p), thr=float(thr[j]))


def _one_task(t, df, n_boot, seed):
    d = df.select("subject_id", y=pl.col(f"y_{t}"), p=pl.col(f"p_{t}")).drop_nulls()
    d = d.filter(pl.col("p").is_not_nan())
    if d.height == 0:
        return None
    y = d["y"].to_numpy().astype(int); p = d["p"].to_numpy().astype(float); s = d["subject_id"].to_numpy()
    pt = _point(y, p)
    subj, inv = np.unique(s, return_inverse=True)
    order = np.argsort(inv, kind="stable"); inv_s = inv[order]; bounds = np.searchsorted(inv_s, np.arange(len(subj) + 1))
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in ["auroc", "auprc", "sens", "spec", "brier"]}
    for _ in range(n_boot):
        pick = rng.integers(0, len(subj), len(subj))
        idx = np.concatenate([order[bounds[i]:bounds[i + 1]] for i in pick])
        r = _point(y[idx], p[idx])
        for k in boots:
            boots[k].append(r[k])
    row = dict(task=t, organ=t.rsplit("_", 1)[0], horizon=t.rsplit("_", 1)[1], n=len(y), n_subjects=len(subj),
               n_pos=int(y.sum()), prevalence=float(y.mean()), youden_thr=pt["thr"])
    for k in boots:
        b = np.array(boots[k], dtype=float)
        row[k] = pt[k]; row[f"{k}_lo"] = float(np.nanpercentile(b, 2.5)); row[f"{k}_hi"] = float(np.nanpercentile(b, 97.5))
    return row


def _one_task_fast(t, df, n_boot, seed, chunk: int = 20):
    """_one_task with the bootstrap computed from per-subject multiplicities on scores sorted once.

    Same estimands (subject-level percentile bootstrap of AUROC, AUPRC, Brier, and sensitivity and
    specificity at the Youden threshold re-estimated in each replicate), the same point estimates
    and the same subject draws (the random stream is consumed in the same order), so the intervals
    equal _one_task's (selftest_fast_paths.py).  Needed on full grids (> 1M rows per task), where
    concatenating resampled rows 1,000 times per task takes hours.  BENCH_METRICS_FAST=1 selects it.
    """
    d = df.select("subject_id", y=pl.col(f"y_{t}"), p=pl.col(f"p_{t}")).drop_nulls()
    d = d.filter(pl.col("p").is_not_nan())
    if d.height == 0:
        return None
    y = d["y"].to_numpy().astype(int); p = d["p"].to_numpy().astype(float); s = d["subject_id"].to_numpy()
    pt = _point(y, p)
    row = dict(task=t, organ=t.rsplit("_", 1)[0], horizon=t.rsplit("_", 1)[1], n=len(y), n_subjects=int(len(np.unique(s))),
               n_pos=int(y.sum()), prevalence=float(y.mean()), youden_thr=pt["thr"])
    keys = ["auroc", "auprc", "sens", "spec", "brier"]
    boots = {k: [] for k in keys}
    if len(np.unique(y)) == 2:
        order = np.argsort(-p, kind="stable")
        ys = y[order].astype(np.float32); ps = p[order]
        _, sidx = np.unique(s[order], return_inverse=True); n_subj = sidx.max() + 1
        starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])          # first row of each tied-score group
        se = ((ps - ys) ** 2).astype(np.float32)
        rng = np.random.default_rng(seed)
        for b0 in range(0, n_boot, chunk):
            nb = min(chunk, n_boot - b0)
            picks = rng.integers(0, n_subj, size=(nb, n_subj))
            cnt = np.zeros((nb, n_subj), dtype=np.float32)
            np.add.at(cnt, (np.repeat(np.arange(nb), n_subj), picks.ravel()), 1.0)
            w = cnt[:, sidx]
            P = np.add.reduceat(w * ys, starts, axis=1).astype(np.float64)
            N = np.add.reduceat(w * (1 - ys), starts, axis=1).astype(np.float64)
            cP = np.cumsum(P, axis=1); cN = np.cumsum(N, axis=1)
            tp, tn = cP[:, -1], cN[:, -1]
            with np.errstate(divide="ignore", invalid="ignore"):
                auc = (N * (cP - 0.5 * P)).sum(axis=1) / (tp * tn)
                apr = (P * np.where(cP + cN > 0, cP / (cP + cN), 0.0)).sum(axis=1) / tp
                tpr = cP / tp[:, None]; fpr = cN / tn[:, None]
                j = np.argmax(np.nan_to_num(tpr - fpr, nan=-1.0), axis=1); r = np.arange(nb)
                sens, spec = tpr[r, j], 1 - fpr[r, j]
                brier = (w * se).sum(axis=1, dtype=np.float64) / w.sum(axis=1, dtype=np.float64)
            bad = (tp == 0) | (tn == 0)
            for k, v in zip(keys, (auc, apr, sens, spec, brier)):
                v = np.asarray(v, dtype=float).copy()
                if k != "brier":
                    v[bad] = np.nan
                boots[k].append(v)
    for k in keys:
        b = np.concatenate(boots[k]) if boots[k] else np.array([np.nan])
        row[k] = pt[k]; row[f"{k}_lo"] = float(np.nanpercentile(b, 2.5)); row[f"{k}_hi"] = float(np.nanpercentile(b, 97.5))
    return row


if os.environ.get("BENCH_METRICS_FAST", "") == "1":
    _one_task_slow, _one_task = _one_task, _one_task_fast


def evaluate(model: str, site: str, n_boot: int = N_BOOT, seed: int = SEED, n_jobs: int = int(os.environ.get("BENCH_METRICS_JOBS", "6"))) -> pl.DataFrame:
    pr = pl.read_parquet(BENCH_ROOT / "preds" / model / f"{site}.parquet")
    lab = pl.read_parquet(BENCH_ROOT / "labels" / site / "labels_wide.parquet").filter(pl.col("sampled"))
    df = pr.join(lab.select(["subject_id", "stay_id", "prediction_time"] + [f"y_{t}" for t in TASKS]), on=["subject_id", "stay_id", "prediction_time"], how="inner")
    tasks = [t for t in TASKS if f"p_{t}" in df.columns]
    out = Parallel(n_jobs=n_jobs, backend="loky")(delayed(_one_task)(t, df, n_boot, seed + i) for i, t in enumerate(tasks))
    rows = []
    for row in out:
        if row is None:
            continue
        row = dict(model=model, site=site, **row)
        rows.append(row)
        print(f"  [{model}/{site}] {row['task']:12s} AUROC={row['auroc']:.3f} [{row['auroc_lo']:.3f},{row['auroc_hi']:.3f}] AUPRC={row['auprc']:.3f} Brier={row['brier']:.3f}", flush=True)
    return pl.DataFrame(rows)


if __name__ == "__main__":
    import sys
    model, site = sys.argv[1], sys.argv[2]
    res = evaluate(model, site)
    out = BENCH_ROOT / "results" / "per_model"; out.mkdir(parents=True, exist_ok=True)
    res.write_csv(out / f"{model}__{site}.csv")
