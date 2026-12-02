#!/usr/bin/env python
"""Supplementary analyses on the Frame C benchmark that the manuscript cites but the main
pipeline does not emit.  Read-only with respect to every existing output: each analysis writes
its own CSV under BENCH_ROOT/results/ and nothing else is modified.

  noise       refit reproducibility: 'prism' vs 'prism_ablation_full' (same recipe, fitted twice)
  censoring   AUROC of the existing 'prism' predictions scored against the fully-observed-window
              labels (labels_wide_obscens.parquet) instead of the observed-part convention
  early       6h-task AUROC and charting density in the first 24h of a stay vs later, per site
  leadtime    lead time among true-positive enrolments, 24h and 72h tasks, per organ and pooled
  casemix     MGB 24h AUROC under resampled hour-0 SOFA>=2 composition (90 / 50 / 20 %)
  coverage    share of ICU patients with at least one record of each feature measure, per site
  cohort      patients, stays, age, sex, length of stay, in-hospital death, per site

Run: conda run -n bench python framec_supp_analyses.py [name ...]     (default: all)
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
import polars as pl
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from common import BENCH_ROOT, ORGANS, SITES, HORIZONS_H, SEED
from enrichment_framec import load, calibrate, onset_k, stay_table, summarise, recall_matched_threshold
from features_prism import MEASURES

RES = BENCH_ROOT / "results"
KEYS = ["subject_id", "stay_id", "prediction_time"]


def _auc(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    return (roc_auc_score(y[m], p[m]) if m.sum() and len(np.unique(y[m])) == 2 else np.nan), int(m.sum()), float(np.nanmean(y[m])) if m.sum() else np.nan


def noise() -> None:
    d = pd.read_csv(RES / "fm_benchmark_mgb_trained_full_metrics.csv")
    a = d[d.model == "prism"].set_index(["site", "task"]).auroc
    b = d[d.model == "prism_ablation_full"].set_index(["site", "task"]).auroc
    x = (a - b).dropna().rename("delta").reset_index()
    x["abs_delta"] = x.delta.abs()
    x.to_csv(RES / "refit_noise_framec.csv", index=False, float_format="%.6f")
    print(f"[noise] cells={len(x)} max|d|={x.abs_delta.max():.4f} median|d|={x.abs_delta.median():.4f}")
    print(x.groupby("site").abs_delta.agg(["max", "median"]).round(4).to_string())


def censoring() -> None:
    rows = []
    for site in SITES:
        pred = pl.read_parquet(BENCH_ROOT / "preds" / "prism" / f"{site}.parquet")
        labs = {c: pl.read_parquet(BENCH_ROOT / "labels" / site / f"labels_wide{s}.parquet").filter(pl.col("sampled"))
                for c, s in (("observed_part", ""), ("fully_observed", "_obscens"))}
        for organ in ORGANS:
            for h in HORIZONS_H:
                t = f"{organ}_{h}h"
                r = dict(site=site, organ=organ, horizon_h=h)
                for conv, lab in labs.items():
                    j = lab.select(KEYS + [f"y_{t}"]).join(pred.select(KEYS + [f"p_{t}"]), on=KEYS, how="inner")
                    auc, n, prev = _auc(j[f"y_{t}"].to_numpy().astype(float), j[f"p_{t}"].to_numpy().astype(float))
                    r.update({f"auroc_{conv}": auc, f"n_{conv}": n, f"prev_{conv}": prev})
                r["delta"] = r["auroc_fully_observed"] - r["auroc_observed_part"]
                rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(RES / "censoring_sensitivity_framec.csv", index=False, float_format="%.6f")
    m = d.groupby(["site", "horizon_h"])[["auroc_observed_part", "auroc_fully_observed", "delta"]].mean().round(4)
    print("[censoring] mean over organs"); print(m.unstack("site").to_string())
    print("largest |delta| cells"); print(d.loc[d.delta.abs().nlargest(6).index].round(4).to_string(index=False))


def early() -> None:
    rows = []
    for site in SITES:
        lab = pl.read_parquet(BENCH_ROOT / "labels" / site / "labels_wide.parquet").filter(pl.col("sampled"))
        pred = pl.read_parquet(BENCH_ROOT / "preds" / "prism" / f"{site}.parquet")
        ft = pl.read_parquet(BENCH_ROOT / "features" / "prism" / f"{site}.parquet")
        meas = [c for c in ft.columns if c.endswith("_measured")]
        ft = ft.select(KEYS + [pl.mean_horizontal(meas).alias("frac_measured"), "n_obs_so_far"])
        j = (lab.select(KEYS + ["k"] + [f"y_{o}_{h}h" for o in ORGANS for h in (6, 18)])
                .join(pred.select(KEYS + [f"p_{o}_{h}h" for o in ORGANS for h in (6, 18)]), on=KEYS)
                .join(ft, on=KEYS).to_pandas())
        j["phase"] = np.where(j.k < 4, "first_24h", "later")
        for phase, s in list(j.groupby("phase")) + [("all", j)]:
            for organ in ORGANS:
                r = dict(site=site, phase=phase, organ=organ, frac_measured=float(s.frac_measured.mean()))
                for h in (6, 18):
                    r[f"auroc_{h}h"], r[f"n_{h}h"], r[f"prev_{h}h"] = _auc(s[f"y_{organ}_{h}h"].to_numpy(float), s[f"p_{organ}_{h}h"].to_numpy(float))
                rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(RES / "early_window_framec.csv", index=False, float_format="%.6f")
    print("[early] 6h AUROC by phase"); print(d.pivot_table(index=["site", "organ"], columns="phase", values="auroc_6h").round(3).to_string())
    print("share of rows in first 24h / frac of 21 measures charted in the 24h window")
    print(d[d.organ == "cardio"].pivot_table(index="site", columns="phase", values=["frac_measured", "n_6h"]).round(3).to_string())
    a = d[d.phase == "all"]; a = a.assign(rise=a.auroc_18h - a.auroc_6h)
    print("18h minus 6h AUROC"); print(a.pivot_table(index="organ", columns="site", values="rise").round(3).to_string())


def leadtime() -> None:
    rows = []
    for h in (24, 72):
        iso = {}
        for site in SITES:
            d = load(site, "prism", h)
            pooled = []
            for organ in ORGANS:
                y_col, p_col = f"y_{organ}_{h}h", f"p_{organ}_{h}h"
                sub = d[d[y_col].notna() & d[p_col].notna()].copy().rename(columns={y_col: "y"})
                sub["y"] = sub["y"].astype(int)
                onset = onset_k(d, organ)
                raw = sub[p_col].to_numpy(float)
                if site == "mgb":
                    p = calibrate(raw, sub["y"].to_numpy(), sub["fold"].to_numpy())
                    iso[organ] = IsotonicRegression(out_of_bounds="clip").fit(raw, sub["y"].to_numpy())
                else:
                    p = iso[organ].predict(raw)
                r_sofa = summarise(stay_table(sub, sub["sofa_total"].fillna(0).to_numpy() >= 2, onset))
                thr = recall_matched_threshold(sub, p, onset, r_sofa["recall"])
                st = stay_table(sub, p >= thr, onset)
                lead = st["lead_h"].dropna().to_numpy()
                pooled.append(lead)
                rows.append(_lead_row(site, h, organ, lead, summarise(st)))
            rows.append(_lead_row(site, h, "pooled", np.concatenate(pooled), None))
    d = pd.DataFrame(rows); d.to_csv(RES / "leadtime_framec.csv", index=False, float_format="%.6f")
    print("[leadtime]"); print(d.round(3).to_string(index=False))


def _lead_row(site, h, organ, lead, r):
    q = (lambda x: float(np.percentile(lead, x))) if lead.size else (lambda x: np.nan)
    return dict(site=site, horizon_h=h, organ=organ, n_tp=int(lead.size), median_h=q(50), q25_h=q(25), q75_h=q(75),
                frac_ge6=float((lead >= 6).mean()) if lead.size else np.nan,
                frac_ge12=float((lead >= 12).mean()) if lead.size else np.nan,
                frac_ge24=float((lead >= 24).mean()) if lead.size else np.nan,
                precision=(r or {}).get("precision", np.nan), recall=(r or {}).get("recall", np.nan))


def casemix(n_stays: int = 1000, n_rep: int = 5) -> None:
    lab = pl.read_parquet(BENCH_ROOT / "labels" / "mgb" / "labels_wide.parquet").filter(pl.col("sampled"))
    pred = pl.read_parquet(BENCH_ROOT / "preds" / "prism" / "mgb.parquet")
    j = (lab.select(KEYS + ["k", "sofa_total"] + [f"y_{o}_24h" for o in ORGANS])
            .join(pred.select(KEYS + [f"p_{o}_24h" for o in ORGANS]), on=KEYS).to_pandas())
    first = j.sort_values("k").groupby("stay_id").first()
    sick = first.index[first.sofa_total.fillna(0) >= 2].to_numpy(); well = first.index[first.sofa_total.fillna(0) < 2].to_numpy()
    native = len(sick) / (len(sick) + len(well))
    print(f"[casemix] stays={len(first)} native hour-0 SOFA>=2 share={native:.3f} sick={len(sick)} well={len(well)}")
    rows = []
    for frac in (0.9, 0.5, 0.2):
        for rep in range(n_rep):
            rng = np.random.default_rng(SEED + rep)
            ns = int(round(frac * n_stays))
            keep = np.concatenate([rng.choice(sick, ns, replace=False), rng.choice(well, n_stays - ns, replace=False)])
            s = j[j.stay_id.isin(keep)]
            for organ in ORGANS:
                auc, n, prev = _auc(s[f"y_{organ}_24h"].to_numpy(float), s[f"p_{organ}_24h"].to_numpy(float))
                rows.append(dict(sick_share=frac, rep=rep, organ=organ, auroc=auc, n=n, prevalence=prev))
    d = pd.DataFrame(rows); d["native_share"] = native
    d.to_csv(RES / "casemix_framec.csv", index=False, float_format="%.6f")
    print(d.groupby(["organ", "sick_share"]).auroc.agg(["mean", "std"]).round(4).unstack("sick_share").to_string())


def _icu(site: str) -> pl.DataFrame:
    return pl.read_parquet(BENCH_ROOT / "harmonized" / site / "icustays.parquet").filter(pl.col("outtime") > pl.col("intime"))


def coverage() -> None:
    measures = MEASURES["vitals"] + MEASURES["labs"]
    rows = []
    for site in SITES:
        hd = BENCH_ROOT / "harmonized" / site
        subj = _icu(site).select("subject_id").unique()
        n = subj.height
        for tbl in ("vitals", "labs"):
            c = (pl.scan_parquet(hd / f"{tbl}.parquet").filter(pl.col("concept").is_in(measures) & pl.col("value").is_not_null())
                   .join(subj.lazy(), on="subject_id", how="semi")
                   .group_by("concept").agg(pl.col("subject_id").n_unique().alias("n_subjects")).collect())
            for concept, k in c.iter_rows():
                rows.append(dict(site=site, table=tbl, measure=concept, n_subjects=k, n_patients=n, coverage=k / n))
    d = pd.DataFrame(rows); d.to_csv(RES / "measure_coverage_framec.csv", index=False, float_format="%.6f")
    print("[coverage] share of ICU patients with >=1 record"); print(d.pivot_table(index="measure", columns="site", values="coverage").round(3).to_string())
    print("measures expected but absent:", {s: sorted(set(measures) - set(d[d.site == s].measure)) for s in SITES})


def cohort() -> None:
    rows = []
    for site in SITES:
        icu = _icu(site)
        pt = pl.read_parquet(BENCH_ROOT / "harmonized" / site / "patients.parquet").join(icu.select("subject_id").unique(), on="subject_id", how="semi")
        lab = pl.read_parquet(BENCH_ROOT / "labels" / site / "labels_wide.parquet", columns=["subject_id", "stay_id", "sampled"])
        los = ((icu["outtime"] - icu["intime"]).dt.total_seconds() / 86400).to_numpy()
        age = pt["age"].drop_nulls().to_numpy()
        sex = pt["sex"].drop_nulls()
        death = icu["in_hospital_death"]
        rows.append(dict(site=site, n_patients=pt.height, n_stays=icu.height,
                         age_median=float(np.median(age)), age_q25=float(np.percentile(age, 25)), age_q75=float(np.percentile(age, 75)),
                         age_missing=int(pt["age"].null_count()),
                         male_frac=float((sex == "M").mean()), sex_missing=int(pt["sex"].null_count()),
                         los_days_median=float(np.median(los)), los_days_q25=float(np.percentile(los, 25)), los_days_q75=float(np.percentile(los, 75)),
                         in_hospital_death_frac=float(death.drop_nulls().cast(pl.Float64).mean()) if death.null_count() < len(death) else np.nan,
                         death_missing=int(death.null_count()),
                         grid_subjects=lab["subject_id"].n_unique(), grid_stays=lab["stay_id"].n_unique(), grid_points=lab.height,
                         eval_subjects=lab.filter(pl.col("sampled"))["subject_id"].n_unique(),
                         eval_stays=lab.filter(pl.col("sampled"))["stay_id"].n_unique(),
                         eval_grid_points=int(lab["sampled"].sum())))
    d = pd.DataFrame(rows); d.to_csv(RES / "cohort_framec.csv", index=False, float_format="%.6f")
    print("[cohort]"); print(d.T.to_string())


ALL = dict(noise=noise, censoring=censoring, early=early, leadtime=leadtime, casemix=casemix, coverage=coverage, cohort=cohort)

if __name__ == "__main__":
    pd.set_option("display.width", 220)
    for name in (sys.argv[1:] or list(ALL)):
        ALL[name]()
