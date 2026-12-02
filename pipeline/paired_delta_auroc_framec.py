#!/usr/bin/env python
"""Paired subject-level bootstrap of dAUROC on the Frame C benchmark, all three sites.

Same method as paired_delta_auroc.py (resample whole subjects, the SAME replicate for both arms
and for all 12 tasks of a pair, percentile CI), with three differences:
  * the arms are arbitrary model ids, so the 249-feature model ('prism') can be the PRISM arm --
    paired_delta_auroc.py hard-codes 'prism_features_lgbm', the 231-feature store;
  * every site is scored (MGB out-of-fold; MIMIC / eICU = MGB-fit applied unchanged);
  * the p-value is two-sided, and Benjamini-Hochberg q-values are added within each family.

Families (multiplicity is corrected within family x site; 'mean' rows are summaries, uncorrected):
  benchmark      : prism vs each foundation model and each non-deep-learning floor
  head           : prism vs prism249_lr                 (249 features fixed, head varies)
  representation : prism249_lr vs each foundation model (linear head fixed)
  lab            : prism vs lab_baseline                (all features vs the defining measure alone)
  reference      : prism_full_bench vs prism            (full-grid training vs the size-matched fit)
  fullgrid       : prism_full_bench vs each foundation model (the full-grid model on the benchmark rows;
                   only with --families fullgrid, written to paired_delta_auroc_framec_fullgrid.csv)
  hourleak       : prism vs ethos_hourleak (ETHOS cut at "stamped at or before t_k"; --families hourleak)
A pair with no stored predictions at a site is skipped and reported.

Run: BENCH_HORIZONS=6,24 conda run -n bench python paired_delta_auroc_framec.py [--cohort sepsis]
Out: BENCH_ROOT/results/paired_delta_auroc_framec.csv, or <cohort dir>/paired_delta_auroc.csv with
     --cohort (cohort.py): the same comparisons on that cohort's rows and sites, nothing refitted.
"""
from __future__ import annotations
import numpy as np, pandas as pd, polars as pl
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
import argparse
import os
import cohort as cohort_mod
from common import BENCH_ROOT, SEED, SITES
from probe_eval import TASKS

N_BOOT = 1000
CHUNK = int(os.environ.get("PAIRED_CHUNK", "20"))      # replicates per pass (memory)
FMS = ["ethos", "genhpf", "cehrbert", "cehrgpt", "delphi"]
FLOORS = ["medstab_official", "bag_of_codes"]      # MEDS-Tab: the official-package run (pipeline_medstab_official)
# The head and representation families run on PRISM's own 249-feature matrix (prism249_lr is the
# foundation models' linear head on it, run_prism_heads249.py).  They used to run on an older
# 231-feature store, which made "prism vs. probe" change features and head together.
PAIRS = ([("benchmark", "prism", m) for m in FMS + FLOORS]
         + [("head", "prism", "prism249_lr")]
         + [("representation", "prism249_lr", m) for m in FMS]
         + [("lab", "prism", "lab_baseline")]
         # reference row: the full-grid models (run_prism.py --full) on the benchmark rows, against the
         # size-matched primary comparator `prism` (fitted on the benchmark subset only)
         + [("reference", "prism_full_bench", "prism")])
EXTRA_PAIRS = ([("fullgrid", "prism_full_bench", m) for m in FMS]     # opt-in: --families fullgrid
               + [("hourleak", "prism", "ethos_hourleak")]            # opt-in: the uncorrected-cut ETHOS (before BENCH_FLOOR_HOUR)
               # opt-in: size-matched PRISM under the same last-completed-clock-hour cut as the foundation models
               + [("floorhr", "prism_floorhr", m) for m in FMS + FLOORS])
KEYS = ["subject_id", "stay_id", "prediction_time"]
COHORT = None            # set by --cohort; module-level so the loky workers see it via the job args


def load_pair(site: str, model_a: str, model_b: str, cohort: str | None = None) -> pd.DataFrame:
    lab = pl.read_parquet(BENCH_ROOT / "labels" / site / "labels_wide.parquet").filter(pl.col("sampled"))
    if cohort:
        lab = lab.join(cohort_mod.row_flags(site, cohort), on=["stay_id", "k"], how="left").filter(pl.col("keep"))
    arms = []
    for tag, m in (("a", model_a), ("b", model_b)):
        arms.append(pl.read_parquet(BENCH_ROOT / "preds" / m / f"{site}.parquet")
                      .select(KEYS + [f"p_{t}" for t in TASKS]).rename({f"p_{t}": f"{tag}_{t}" for t in TASKS}))
    return (lab.select(KEYS + [f"y_{t}" for t in TASKS]).join(arms[0], on=KEYS, how="inner")
               .join(arms[1], on=KEYS, how="inner").to_pandas())


def delta_reference(y, pa, pb, iv, picks) -> np.ndarray:
    """dAUROC per replicate with sklearn, one replicate at a time (the earlier implementation)."""
    d = np.full(len(picks), np.nan)
    for i, cnt in enumerate(picks):
        w = cnt[iv].astype(float)
        if w.sum() == 0 or len(np.unique(y[w > 0])) < 2:
            continue
        d[i] = roc_auc_score(y, pa, sample_weight=w) - roc_auc_score(y, pb, sample_weight=w)
    return d


def _sorted(y, p):
    order = np.argsort(-p, kind="stable"); ps = p[order]
    return order, y[order].astype(np.float32), np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])


def _wauc(w, srt) -> np.ndarray:
    """Weighted AUROC of each row of w (replicates x rows), ties counted 1/2."""
    order, ys, starts = srt
    wo = w[:, order]
    P = np.add.reduceat(wo * ys, starts, axis=1).astype(np.float64)
    N = np.add.reduceat(wo * (1 - ys), starts, axis=1).astype(np.float64)
    cP = np.cumsum(P, axis=1)
    tp, tn = cP[:, -1], N.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((tp > 0) & (tn > 0), (N * (cP - 0.5 * P)).sum(axis=1) / (tp * tn), np.nan)


def delta_fast(y, pa, pb, iv, picks) -> np.ndarray:
    """Same replicates and the same statistic as delta_reference, from scores sorted once per arm.
    Agrees with it to floating-point error (selftest_fast_paths.py); needed on full grids."""
    sa, sb = _sorted(y, pa), _sorted(y, pb)
    out = []
    for b0 in range(0, len(picks), CHUNK):
        w = picks[b0:b0 + CHUNK][:, iv].astype(np.float32)
        out.append(_wauc(w, sa) - _wauc(w, sb))
    return np.concatenate(out)


def one_pair(family: str, site: str, model_a: str, model_b: str, cohort: str | None = None) -> list[dict]:
    df = load_pair(site, model_a, model_b, cohort)
    subj, inv = np.unique(df["subject_id"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(SEED)                      # same replicates for every pair of a site
    picks = np.stack([np.bincount(rng.integers(0, len(subj), len(subj)), minlength=len(subj)) for _ in range(N_BOOT)]).astype(np.int32)
    point, boots = {}, {}
    for t in TASKS:
        y, pa, pb = df[f"y_{t}"].to_numpy(float), df[f"a_{t}"].to_numpy(float), df[f"b_{t}"].to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(pa) & np.isfinite(pb)
        y, pa, pb, iv = y[ok].astype(int), pa[ok], pb[ok], inv[ok]
        point[t] = (roc_auc_score(y, pa), roc_auc_score(y, pb), int(ok.sum()), len(np.unique(iv)))
        boots[t] = delta_fast(y, pa, pb, iv, picks)

    def row(organ, horizon, aa, ab, d, n, ns):
        return dict(family=family, site=site, model_a=model_a, model_b=model_b, organ=organ, horizon=horizon,
                    n=n, n_subjects=ns, auroc_a=aa, auroc_b=ab, delta=aa - ab,
                    delta_lo=float(np.nanpercentile(d, 2.5)), delta_hi=float(np.nanpercentile(d, 97.5)),
                    p_two_sided=float(min(1.0, 2 * min(np.nanmean(d <= 0), np.nanmean(d >= 0)))))
    rows = []
    for t in TASKS:
        organ, h = t.rsplit("_", 1)
        aa, ab, n, ns = point[t]
        rows.append(row(organ, h, aa, ab, boots[t], n, ns))
    for h in sorted({t.rsplit("_", 1)[1] for t in TASKS}, key=lambda s: int(s[:-1])):
        ts = [t for t in TASKS if t.endswith(f"_{h}")]
        aa = float(np.mean([point[t][0] for t in ts])); ab = float(np.mean([point[t][1] for t in ts]))
        rows.append(row("mean", h, aa, ab, np.nanmean(np.stack([boots[t] for t in ts]), axis=0), np.nan, np.nan))
    m6 = next(r for r in rows if r["organ"] == "mean" and r["horizon"] == "6h")
    print(f"[{site}] {model_a} - {model_b}: mean dAUROC 6h={m6['delta']:+.4f} "
          f"[{m6['delta_lo']:+.4f},{m6['delta_hi']:+.4f}]", flush=True)
    return rows


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values."""
    order = np.argsort(p); q = np.empty(len(p))
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1]
    return np.minimum(q, 1.0)


def main():
    assert all(t.endswith(("_6h", "_24h")) for t in TASKS), "run with BENCH_HORIZONS=6,24: the comparators have only these"
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default=None); ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--families", nargs="+", default=None,
                    help="run only these families (BH within family x site is unaffected) and write a separate file")
    ap.add_argument("--force", action="store_true")
    a_ = ap.parse_args()
    pairs = [p for p in PAIRS + EXTRA_PAIRS if p[0] in a_.families] if a_.families else PAIRS
    sites = cohort_mod.sites(a_.cohort) if a_.cohort else SITES
    have = lambda m, s: (BENCH_ROOT / "preds" / m / f"{s}.parquet").exists()
    jobs = [(f, s, a, b, a_.cohort) for s in sites for f, a, b in pairs if have(a, s) and have(b, s)]
    for s in sites:
        for f, a, b in pairs:
            if not (have(a, s) and have(b, s)):
                print(f"[skip] {f}: {a} vs {b} at {s}: no stored predictions", flush=True)
    rows = [r for rs in Parallel(n_jobs=min(a_.jobs, len(jobs)), backend="loky")(delayed(one_pair)(*j) for j in jobs) for r in rs]
    df = pd.DataFrame(rows)
    df["q_bh"] = np.nan
    cell = df.organ != "mean"
    for _, idx in df[cell].groupby(["family", "site"]).groups.items():
        df.loc[idx, "q_bh"] = bh(df.loc[idx, "p_two_sided"].to_numpy())
    out = (cohort_mod.out_dir(a_.cohort) / "paired_delta_auroc.csv") if a_.cohort else BENCH_ROOT / "results" / "paired_delta_auroc_framec.csv"
    if a_.families:
        out = out.with_name(out.stem + "_" + "_".join(a_.families) + ".csv")
        if out.exists() and not a_.force:
            raise SystemExit(f"refusing to overwrite {out} (pass --force)")
    df.to_csv(out, index=False, float_format="%.6f")
    print(f"wrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
