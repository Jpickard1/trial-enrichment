#!/usr/bin/env python
"""Does the token-budget lookback explain the PRISM-vs-foundation-model differences?

Reads token_density/<model>/<site>.parquet (token_density.py) and writes two tables.

token_density_summary.csv, one row per model x site:
  share of grid rows whose context was truncated, the density (units stamped in the 24 h before
  prediction_time), the effective lookback, and `short24`: the share of rows where the context
  reaches back less than 24 h although at least 24 h of history existed, i.e. where the
  embedding saw a shorter window than PRISM's explicit 24 h.  The same quantities are given by
  per-subject density tercile (a subject's density = mean n_24h over its grid rows).

token_density_delta_auroc.csv, one row per model x site x task x stratum:
  paired dAUROC (prism - model) within strata, and the contrast between the extreme strata, with
  a subject-level bootstrap (same replicate for both arms and all strata; strata are fixed
  before resampling).  Two stratifications:
    tercile  per-subject density tercile            contrast high-low
    window   row-level: `short` = short24 rows, `full` = every other embedded row
                                                    contrast short-full (only if >= 1% short)
  A lookback confound predicts both contrasts are positive: PRISM's margin should widen where
  the model's window is shortest.

Run: BENCH_HORIZONS=6,24 conda run -n bench python token_density_report.py
"""
from __future__ import annotations
import os
import numpy as np, pandas as pd, polars as pl
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from common import BENCH_ROOT, SEED, SITES
from probe_eval import TASKS, load_grid

N_BOOT = 500
MODELS = ["ethos", "genhpf", "cehrgpt", "cehrbert", "delphi"]
STRATIFIED = ["ethos", "genhpf", "cehrgpt", "cehrbert"]     # Delphi sees diagnoses only: no in-stay density
KEYS = ["subject_id", "stay_id", "k"]
TERC = ["low", "mid", "high"]
FAMILIES = [("tercile", TERC, ("high", "low")), ("window", ["full", "short"], ("short", "full"))]
MIN_SHORT = 0.01


def load_density(model: str, site: str) -> pl.DataFrame | None:
    p = BENCH_ROOT / "token_density" / model / f"{site}.parquet"
    if not p.exists():
        return None
    d = pl.read_parquet(p).with_columns(
        short24=pl.col("truncated") & (pl.col("lookback_h") < 24) & (pl.col("avail_h") >= 24))
    subj = d.filter(pl.col("n_ctx") > 0).group_by("subject_id").agg(density=pl.col("n_24h").mean())
    q1, q2 = subj["density"].quantile(1 / 3), subj["density"].quantile(2 / 3)
    subj = subj.with_columns(tercile=pl.when(pl.col("density") <= q1).then(pl.lit("low"))
                             .when(pl.col("density") <= q2).then(pl.lit("mid")).otherwise(pl.lit("high")))
    return d.join(subj, on="subject_id", how="left").with_columns(
        window=pl.when(pl.col("n_ctx") == 0).then(None).when(pl.col("short24")).then(pl.lit("short")).otherwise(pl.lit("full")))


def summarize(model: str, site: str, d: pl.DataFrame) -> list[dict]:
    rows = []
    for name, sub in [("all", d)] + [(t, d.filter(pl.col("tercile") == t)) for t in TERC]:
        e = sub.filter(pl.col("n_ctx") > 0)
        q = lambda c, p: float(e[c].quantile(p)) if e.height else np.nan
        mean = lambda c: float(e[c].mean()) if e.height else np.nan
        rows.append(dict(model=model, site=site, stratum=name, n_rows=sub.height, n_subjects=sub["subject_id"].n_unique(),
                         embedded=e.height / max(sub.height, 1), truncated=mean("truncated"),
                         n24_q25=q("n_24h", .25), n24_med=q("n_24h", .5), n24_q75=q("n_24h", .75),
                         lookback_q25=q("lookback_h", .25), lookback_med=q("lookback_h", .5), lookback_q75=q("lookback_h", .75),
                         lookback_lt24=float((e["lookback_h"] < 24).mean()) if e.height else np.nan, short24=mean("short24")))
    return rows


def delta_auroc(model: str, site: str, d: pl.DataFrame, col: str, strata: list[str], contrast: tuple[str, str]) -> list[dict]:
    lab = load_grid(site).select(KEYS + ["prediction_time"] + [f"y_{t}" for t in TASKS])
    pk = ["subject_id", "stay_id", "prediction_time"]
    arm = lambda m, tag: (pl.read_parquet(BENCH_ROOT / "preds" / m / f"{site}.parquet")
                          .select(pk + [f"p_{t}" for t in TASKS]).rename({f"p_{t}": f"{tag}_{t}" for t in TASKS}))
    df = (lab.join(d.select(KEYS + [col]), on=KEYS, how="inner").join(arm("prism", "a"), on=pk, how="inner")
             .join(arm(model, "b"), on=pk, how="inner").filter(pl.col(col).is_not_null()).to_pandas())
    subj, inv = np.unique(df["subject_id"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(SEED)
    picks = [np.bincount(rng.integers(0, len(subj), len(subj)), minlength=len(subj)) for _ in range(N_BOOT)]
    terc = df[col].to_numpy(); TERC = strata; hi_s, lo_s = contrast; cname = f"{hi_s}-{lo_s}"
    point, boots = {}, {}
    for t in TASKS:
        y, pa, pb = df[f"y_{t}"].to_numpy(float), df[f"a_{t}"].to_numpy(float), df[f"b_{t}"].to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(pa) & np.isfinite(pb)
        for s in TERC:
            m = ok & (terc == s)
            ys, a, b, iv = y[m].astype(int), pa[m], pb[m], inv[m]
            dd = np.full(N_BOOT, np.nan)
            if len(np.unique(ys)) < 2:
                point[t, s] = (np.nan, np.nan, int(m.sum()), 0); boots[t, s] = dd; continue
            point[t, s] = (roc_auc_score(ys, a), roc_auc_score(ys, b), int(m.sum()), int(ys.sum()))
            for i, cnt in enumerate(picks):
                w = cnt[iv].astype(float)
                if len(np.unique(ys[w > 0])) == 2:
                    dd[i] = roc_auc_score(ys, a, sample_weight=w) - roc_auc_score(ys, b, sample_weight=w)
            boots[t, s] = dd

    def row(organ, h, stratum, aa, ab, dd, n, ev):
        return dict(model=model, site=site, family=col, organ=organ, horizon=h, stratum=stratum, n=n, events=ev, auroc_prism=aa, auroc_model=ab,
                    delta=aa - ab, delta_lo=float(np.nanpercentile(dd, 2.5)), delta_hi=float(np.nanpercentile(dd, 97.5)))
    rows = []
    for t in TASKS:
        organ, h = t.rsplit("_", 1)
        for s in TERC:
            rows.append(row(organ, h, s, *point[t, s][:2], boots[t, s], *point[t, s][2:]))
        hi, lo = point[t, hi_s], point[t, lo_s]
        rows.append(row(organ, h, cname, hi[0] - lo[0], hi[1] - lo[1], boots[t, hi_s] - boots[t, lo_s], np.nan, np.nan))
    for h in sorted({t.rsplit("_", 1)[1] for t in TASKS}, key=lambda s: int(s[:-1])):
        ts = [t for t in TASKS if t.endswith(f"_{h}")]
        mb = {s: np.nanmean(np.stack([boots[t, s] for t in ts]), axis=0) for s in TERC}
        mp = {s: (np.nanmean([point[t, s][0] for t in ts]), np.nanmean([point[t, s][1] for t in ts])) for s in TERC}
        for s in TERC:
            rows.append(row("mean", h, s, *mp[s], mb[s], np.nan, np.nan))
        rows.append(row("mean", h, cname, mp[hi_s][0] - mp[lo_s][0], mp[hi_s][1] - mp[lo_s][1], mb[hi_s] - mb[lo_s], np.nan, np.nan))
    c = next(r for r in rows if r["organ"] == "mean" and r["horizon"] == "24h" and r["stratum"] == cname)
    print(f"[{site}] prism - {model}: 24h mean dAUROC {cname} = {c['delta']:+.4f} [{c['delta_lo']:+.4f},{c['delta_hi']:+.4f}]", flush=True)
    return rows


def main():
    dens = {(m, s): load_density(m, s) for m in MODELS for s in SITES}
    dens = {k: v for k, v in dens.items() if v is not None}
    res = BENCH_ROOT / "results"
    summ = pd.DataFrame([r for (m, s), d in dens.items() for r in summarize(m, s, d)])
    summ.to_csv(res / "token_density_summary.csv", index=False, float_format="%.4f")
    print(summ[summ.stratum == "all"].drop(columns=["stratum", "n_rows", "n_subjects"]).to_string(index=False))
    jobs = [(m, s, d, *f) for (m, s), d in dens.items() if m in STRATIFIED for f in FAMILIES
            if f[0] == "tercile" or (d["window"] == "short").mean() >= MIN_SHORT]
    rows = [r for rs in Parallel(n_jobs=min(len(jobs), int(os.environ.get("BENCH_METRICS_JOBS", "16"))), backend="loky")(delayed(delta_auroc)(*j) for j in jobs) for r in rs]
    pd.DataFrame(rows).to_csv(res / "token_density_delta_auroc.csv", index=False, float_format="%.6f")
    print(f"wrote {res / 'token_density_summary.csv'} and {res / 'token_density_delta_auroc.csv'}")


if __name__ == "__main__":
    main()
