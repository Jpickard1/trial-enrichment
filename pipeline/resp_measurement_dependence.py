#!/usr/bin/env python
"""How much respiratory discrimination depends on how the respiratory score was measured (section 4).

Uses the full-grid models (preds/prism_full_allrows) on every label row.
  a. C6: rows where the score at t_k and at every in-stay grid point of the label window used a
     measured PaO2 and a charted FiO2; n at risk, positives and AUROC with bootstrap CIs, per horizon.
  b. Respiratory 6 h and 24 h AUROC stratified by what the label-defining future sub-scores were
     computed from: PaO2 measured vs SpO2-derived, FiO2 charted vs defaulted to 21% ("mixed" when the
     grid points of a 24 h window differ).  These strata are defined by data recorded AFTER t_k, so
     they describe the label, not a subgroup one could select at prediction time; the same split at
     t_k is reported too.
  c. TreeSHAP on the respiratory 6 h and 24 h boosters (a seeded sample of at-risk rows per site):
     share of total mean |SHAP| on named features and feature groups.
Out: BENCH_ROOT/results/resp_measurement/{c6.csv, strata.csv, shap_shares.csv, shap_top.csv}
Run: python resp_measurement_dependence.py [--jobs 6]
"""
from __future__ import annotations
import argparse
import json
import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from joblib import Parallel, delayed
import label_sensitivity as LS
from common import BENCH_ROOT, HORIZONS_H, GRID_STEP_H, SITES, SEED
from run_prism import MODEL_DIR_FULL

LS.CHUNK = 20
N_SHAP = 20_000


def one(tag: dict, y, p, subj, n_boot, seed):
    au, ap = LS.point(y, p)
    r = dict(**tag, n=len(y), n_pos=int(y.sum()), n_subjects=int(len(np.unique(subj))), prevalence=float(y.mean()) if len(y) else np.nan, auroc=au, auprc=ap)
    r.update(LS.boot(y, p, subj, n_boot, seed)); return r


def frame(site: str) -> pl.DataFrame:
    lab = pl.read_parquet(BENCH_ROOT / "labels" / site / "labels_wide.parquet").sort("subject_id", "stay_id", "k")
    pr = pl.read_parquet(BENCH_ROOT / "preds" / "prism_full_allrows" / f"{site}.parquet")
    assert lab["stay_id"].equals(pr["stay_id"])
    lab = lab.with_columns([pr[f"p_resp_{h}h"] for h in HORIZONS_H])
    s = pl.read_parquet(BENCH_ROOT / "sofa" / site / "sofa6h.parquet").sort("stay_id", "k")
    pa = pl.col("pao2").is_not_null(); fi = pl.col("fio2_setting").is_not_null(); sc = pl.col("sofa_resp").is_not_null()
    ex = [pa.alias("pa0"), fi.alias("fi0")]
    nmax = max(HORIZONS_H) // GRID_STEP_H
    allm = pa & fi
    acc = allm
    for j in range(1, nmax + 1):
        acc = acc & allm.shift(-j).over("stay_id").fill_null(True)
        ex.append(acc.alias(f"c6_{j * GRID_STEP_H}h"))
    for h in (6, 24):
        nb = h // GRID_STEP_H
        # over the future grid points that exist and have a respiratory score: how many used measured PaO2 / charted FiO2
        sc_f = [sc.shift(-j).over("stay_id").fill_null(False) for j in range(1, nb + 1)]
        npts = pl.sum_horizontal([x.cast(pl.Int8) for x in sc_f])
        npa = pl.sum_horizontal([(sc_f[j - 1] & pa.shift(-j).over("stay_id").fill_null(False)).cast(pl.Int8) for j in range(1, nb + 1)])
        nfi = pl.sum_horizontal([(sc_f[j - 1] & fi.shift(-j).over("stay_id").fill_null(False)).cast(pl.Int8) for j in range(1, nb + 1)])
        ex += [pl.when(npa == npts).then(pl.lit("PaO2 measured")).when(npa == 0).then(pl.lit("SpO2-derived")).otherwise(pl.lit("mixed")).alias(f"pa_fut_{h}h"),
               pl.when(nfi == npts).then(pl.lit("FiO2 charted")).when(nfi == 0).then(pl.lit("FiO2 defaulted to 21%")).otherwise(pl.lit("mixed")).alias(f"fi_fut_{h}h")]
    s = s.with_columns(ex)
    keep = ["stay_id", "k", "pa0", "fi0"] + [f"c6_{h}h" for h in HORIZONS_H] + [f"{a}_fut_{h}h" for a in ("pa", "fi") for h in (6, 24)]
    return lab.join(s.select(keep), on=["stay_id", "k"], how="left")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--n-boot", type=int, default=1000); ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    out = BENCH_ROOT / "results" / "resp_measurement"; out.mkdir(parents=True, exist_ok=True)
    jc6, jst, shares, tops = [], [], [], []
    for site in SITES:
        d = frame(site)
        subj = d["subject_id"].to_numpy()
        for h in HORIZONS_H:
            y = d[f"y_resp_{h}h"].to_numpy().astype(float); p = d[f"p_resp_{h}h"].to_numpy(); base = ~np.isnan(y)
            for name, m in (("all at-risk rows", base), ("C6 measured PaO2 and charted FiO2", base & d[f"c6_{h}h"].fill_null(False).to_numpy())):
                jc6.append(delayed(one)(dict(site=site, horizon_h=h, rows=name), y[m].astype(int), p[m], subj[m], a.n_boot, SEED + h))
        for h in (6, 24):
            y = d[f"y_resp_{h}h"].to_numpy().astype(float); p = d[f"p_resp_{h}h"].to_numpy(); base = ~np.isnan(y)
            splits = {"PaO2 source in the label window": d[f"pa_fut_{h}h"].to_numpy(), "FiO2 source in the label window": d[f"fi_fut_{h}h"].to_numpy(),
                      "PaO2 source at t_k": np.where(d["pa0"].to_numpy(), "PaO2 measured", "SpO2-derived"),
                      "FiO2 source at t_k": np.where(d["fi0"].to_numpy(), "FiO2 charted", "FiO2 defaulted to 21%")}
            both = np.char.add(np.char.add(d[f"pa_fut_{h}h"].to_numpy().astype(str), " + "), d[f"fi_fut_{h}h"].to_numpy().astype(str))
            splits["PaO2 x FiO2 source in the label window"] = both
            for sname, v in splits.items():
                for lev in sorted(set(v[base])):
                    m = base & (v == lev)
                    if m.sum() >= 200:
                        jst.append(delayed(one)(dict(site=site, horizon_h=h, split=sname, stratum=lev), y[m].astype(int), p[m], subj[m], a.n_boot, SEED + h))
        # ---- SHAP
        F = pl.read_parquet(BENCH_ROOT / "features" / "prism_full" / f"{site}.parquet")
        for h in (6, 24):
            bst = lgb.Booster(model_file=str(MODEL_DIR_FULL / f"lgbm_resp_{h}h.txt"))
            names = json.loads((MODEL_DIR_FULL / f"lgbm_resp_{h}h.json").read_text())["feature_names"]      # boosters were fitted on arrays
            idx = np.flatnonzero(~np.isnan(d[f"y_resp_{h}h"].to_numpy().astype(float)))
            idx = np.sort(np.random.default_rng(SEED).choice(idx, min(N_SHAP, len(idx)), replace=False))
            X = F[idx.tolist()].select(names).to_numpy().astype(np.float32)
            sv = np.abs(bst.predict(X, pred_contrib=True)[:, :-1]).mean(axis=0); tot = sv.sum()
            imp = pd.Series(sv / tot, index=names)
            grp = {"pao2_measured": ["pao2_measured"], "pao2_hours_since": ["pao2_hours_since"], "all 9 pao2_* columns": [n for n in names if n.startswith("pao2_")],
                   "all 9 spo2_* columns": [n for n in names if n.startswith("spo2_")], "all 9 resp_rate_* columns": [n for n in names if n.startswith("resp_rate_")],
                   "sofa_resp_today/prev/delta/max_so_far (the only FiO2-derived columns)": [n for n in names if n.startswith("sofa_resp_")],
                   "mech_vent": ["mech_vent"], "sofa_total_today + n_organs_dysf_today": ["sofa_total_today", "n_organs_dysf_today"],
                   "n_obs_so_far": ["n_obs_so_far"], "hours_since_icu_admission": ["hours_since_icu_admission"],
                   "all *_measured columns (21)": [n for n in names if n.endswith("_measured")], "all *_hours_since columns (21)": [n for n in names if n.endswith("_hours_since")],
                   "all *_w24_n columns (21)": [n for n in names if n.endswith("_w24_n")]}
            for g, cols in grp.items():
                shares.append(dict(site=site, horizon_h=h, feature_group=g, share_pct=100 * float(imp[cols].sum()),
                                   best_rank=int(imp.rank(ascending=False)[cols].min()), n_rows=len(idx)))
            for rk, (n, v) in enumerate(imp.sort_values(ascending=False).head(15).items(), 1):
                tops.append(dict(site=site, horizon_h=h, rank=rk, feature=n, share_pct=100 * float(v)))
        del F
    pd.DataFrame(shares).to_csv(out / "shap_shares.csv", index=False, float_format="%.3f"); pd.DataFrame(tops).to_csv(out / "shap_top.csv", index=False, float_format="%.3f")
    print(pd.DataFrame(shares).pivot_table(index="feature_group", columns=["site", "horizon_h"], values="share_pct", sort=False).round(2).to_string(), flush=True)
    R = Parallel(n_jobs=a.jobs, backend="loky", verbose=1)(jc6 + jst)
    C6 = pd.DataFrame(R[:len(jc6)]); ST = pd.DataFrame(R[len(jc6):])
    C6.to_csv(out / "c6.csv", index=False, float_format="%.6f"); ST.to_csv(out / "strata.csv", index=False, float_format="%.6f")
    pd.set_option("display.width", 250)
    print(C6[C6.rows.str.startswith("C6")][["site", "horizon_h", "n", "n_pos", "n_subjects", "auroc", "auroc_lo", "auroc_hi"]].round(3).to_string(index=False))
    print(ST[["site", "horizon_h", "split", "stratum", "n", "n_pos", "prevalence", "auroc", "auroc_lo", "auroc_hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
