#!/usr/bin/env python
"""Enrichment against organ-specific comparators, on the same stay-level definitions as
enrichment_framec.py (whose helpers are reused unchanged).

What this adds:
  comparators   total SOFA>=2 and qSOFA>=2 as before, plus rules a trial for that organ could
                actually screen on: the organ's own sub-score equal to 1 at t_k (creatinine
                1.2-1.9, platelets 100-149, bilirubin 1.2-1.9, MAP<70, GCS 13-14, PF 300-399),
                and for renal a KDIGO stage>=1 creatinine rise (aux_flags.py).
  reference     two rules that enrol without any risk information, scored exactly like every
                other rule (true positive = failure within 24 h of the enrolling point):
                  first   enrol every stay at its first at-risk grid point
                  random  enrol every stay at a uniformly random at-risk grid point (expectation)
                Their PPV is the base rate a screening rule has to beat; the any-time case
                share (`base_rate`) is not, because it counts failures at any point in the stay.
  pre-specified for the external sites, PRISM at the threshold that matched the comparator at
                MGB, with the MGB calibrator transported: no target-site outcome is used.
  fixed         PRISM at P > 0.3 / 0.5 / 0.7 on the calibrated score, no comparator involved.
  --subset si   (first pass, superseded) the both-on-record flag of aux_flags.py.
  --cohort C    rows of a named cohort (cohort.py): `sepsis` is the primary analysis, `all_icu`
                the secondary one, the rest sensitivity analyses.  Calibration is NOT refitted
                per cohort: the isotonic calibrator is the one fitted on all MGB rows of the task
                (cross-fitted at MGB, transported externally), then the cohort's rows are kept.

Out: results/enrichment_framec_v2[_<model>][_<subset>].csv            (no --cohort; model tag omitted for prism)
     <cohort dir>/enrichment[_<model>][_h<horizon>].csv                (--cohort; h tag omitted for 24)
Run: conda run -n bench python enrichment_framec_v2.py [--cohort sepsis] [--model prism] [--horizon 24]
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import polars as pl
from sklearn.isotonic import IsotonicRegression
from common import BENCH_ROOT, ORGANS, SITES, N_FOLDS, SEED
import cohort as cohort_mod
from enrichment_framec import load, onset_k, calibrate, stay_table, summarise, boot, LABEL, N_BOOT

KEEP = ["n_stays", "n_cases", "base_rate", "n_flagged", "n_tp", "precision", "recall", "nns",
        "lead_median_h", "frac_lead_ge12", "frac_lead_ge24"]


def fold_ci(st_a: pd.DataFrame, st_b: pd.DataFrame, n_boot: int = N_BOOT) -> tuple[float, float]:
    """Paired subject-level bootstrap of precision(a) / precision(b); both tables hold the same stays."""
    m = st_a[["stay_id", "subject_id", "flagged", "tp"]].merge(st_b[["stay_id", "flagged", "tp"]], on="stay_id", suffixes=("_a", "_b"))
    subj, inv = np.unique(m["subject_id"].to_numpy(), return_inverse=True)
    agg = np.zeros((len(subj), 4))
    np.add.at(agg, inv, m[["tp_a", "flagged_a", "tp_b", "flagged_b"]].to_numpy(float))
    rng = np.random.default_rng(SEED)
    out = np.full(n_boot, np.nan)
    for i in range(n_boot):
        s = agg[rng.integers(0, len(subj), len(subj))].sum(0)
        if s[1] > 0 and s[2] > 0 and s[3] > 0:
            out[i] = (s[0] / s[1]) / (s[2] / s[3])
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def prism_curve(sub: pd.DataFrame, p: np.ndarray, onset: pd.Series) -> pd.DataFrame:
    """Stay-level precision and sensitivity at every candidate threshold.

    Stay-level sensitivity is NOT monotone in the threshold (a low threshold enrols a stay at an
    early grid point, where the call is more often wrong), so matching by bisection can return a
    threshold that misses its target.  The curve is scanned exhaustively instead.

    One pass: a stay is enrolled at threshold t at its first row with p >= t, i.e. at the row whose
    score is the first to exceed the running maximum of the earlier rows, for every t in
    (running maximum before the row, p of the row].  Each such row therefore adds one flagged stay
    (and one true positive if its label is 1) to that interval of candidate thresholds.  Identical
    to summarise(stay_table(sub, p >= t, onset)) at every candidate (prism_curve_reference).
    """
    cand = np.unique(np.quantile(p, np.linspace(0, 1, 401)))
    stay, k, y = sub["stay_id"].to_numpy(), sub["k"].to_numpy(), sub["y"].to_numpy()
    o = np.lexsort((k, stay)); st, pp, yy = stay[o], np.asarray(p, float)[o], y[o]
    first = np.r_[True, st[1:] != st[:-1]]
    gid = np.cumsum(first) - 1
    cm = pd.Series(pp).groupby(gid).cummax().to_numpy()
    prev = np.r_[-np.inf, cm[:-1]]; prev[first] = -np.inf
    lo = np.searchsorted(cand, prev, side="right"); hi = np.searchsorted(cand, pp, side="right")
    m = hi > lo
    flag = np.zeros(len(cand) + 1); tp = np.zeros(len(cand) + 1)
    np.add.at(flag, lo[m], 1.0); np.add.at(flag, hi[m], -1.0)
    np.add.at(tp, lo[m], yy[m].astype(float)); np.add.at(tp, hi[m], -yy[m].astype(float))
    flag, tp = np.cumsum(flag)[:-1], np.cumsum(tp)[:-1]
    n_case = float(np.maximum.reduceat(yy, np.flatnonzero(first)).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(flag > 0, tp / flag, np.nan)
        rec = tp / n_case if n_case else np.full(len(cand), np.nan)
    return pd.DataFrame({"thr": cand, "precision": prec, "recall": rec})


def prism_curve_reference(sub: pd.DataFrame, p: np.ndarray, onset: pd.Series) -> pd.DataFrame:
    """The earlier implementation: one stay table per candidate threshold."""
    cand = np.unique(np.quantile(p, np.linspace(0, 1, 401)))
    r = [summarise(stay_table(sub, p >= t, onset)) for t in cand]
    return pd.DataFrame({"thr": cand, "precision": [x["precision"] for x in r], "recall": [x["recall"] for x in r]})


def match(curve: pd.DataFrame, r_c: dict) -> list[tuple[str, float, bool]]:
    """Operating points of PRISM against one comparator: (rule, threshold, target attained)."""
    out = []
    ok = curve[curve.recall >= r_c["recall"]]
    if len(ok):       # highest threshold reaching the comparator's sensitivity
        out.append(("PRISM (matched sensitivity)", float(ok.thr.max()), True))
    else:             # the comparator is more sensitive than PRISM can be: report PRISM's ceiling
        out.append(("PRISM (matched sensitivity)", float(curve.loc[curve.recall.idxmax(), "thr"]), False))
    ok = curve[curve.precision >= r_c["precision"]]
    if len(ok):       # lowest threshold at least as precise as the comparator
        out.append(("PRISM (matched precision)", float(ok.thr.min()), True))
    return out


def run(model: str, horizon: int, subset: str | None, cohort: str | None = None) -> None:
    rows, mgb_iso, mgb_thr = [], {}, {}
    for site in (cohort_mod.sites(cohort) if cohort else SITES):
        aux = pl.read_parquet(BENCH_ROOT / "sofa" / site / "aux_flags.parquet").select("stay_id", "k", "si", "kdigo").to_pandas()
        d = load(site, model, horizon).merge(aux, on=["stay_id", "k"], how="left")
        if cohort:
            subset = "keep"
            d = d.merge(cohort_mod.row_flags(site, cohort).to_pandas(), on=["stay_id", "k"], how="left")
        for organ in ORGANS:
            y_col, p_col = f"y_{organ}_{horizon}h", f"p_{organ}_{horizon}h"
            sub = d[d[y_col].notna() & d[p_col].notna()].copy().rename(columns={y_col: "y"})
            sub["y"] = sub["y"].astype(int)
            raw = sub[p_col].to_numpy(float)
            arms = {}
            if site == "mgb":
                arms["oof"] = calibrate(raw, sub["y"].to_numpy(), sub["fold"].to_numpy())
                mgb_iso[organ] = IsotonicRegression(out_of_bounds="clip").fit(raw, sub["y"].to_numpy())
            else:
                arms["transported"] = mgb_iso[organ].predict(raw)
                arms["refit"] = calibrate(raw, sub["y"].to_numpy(), np.arange(len(sub)) % N_FOLDS)
            if subset:
                keep = sub[subset].fillna(False).to_numpy(bool)
                sub = sub[keep]; arms = {a: p[keep] for a, p in arms.items()}
            if sub["y"].sum() < 20:
                print(f"[{site}/{organ}] skipped (n_pos={int(sub['y'].sum())})"); continue
            onset = onset_k(d, organ)
            base = dict(site=site, organ=organ, organ_label=LABEL[organ], horizon_h=horizon, model=model, subset=cohort or subset or "all")

            curves = {a: prism_curve(sub, p, onset) for a, p in arms.items()}
            st_first = stay_table(sub, np.ones(len(sub), bool), onset)
            pi_first = summarise(st_first)["precision"]
            pi_random = float(sub.groupby("stay_id")["y"].mean().mean())
            base.update(pi_first=pi_first, pi_random=pi_random)
            rows.append({**base, "arm": "reference", "rule": "enrol at first at-risk point", **{k: summarise(st_first)[k] for k in KEEP}, **boot(st_first, keys=("precision", "recall"))})

            for arm, p in arms.items():
                for t in (0.3, 0.5, 0.7):
                    st = stay_table(sub, p >= t, onset); r = summarise(st)
                    rows.append({**base, "arm": arm, "rule": f"PRISM P>{t}", "threshold": t, **{k: r[k] for k in KEEP},
                                 **(boot(st, keys=("precision", "recall")) if r["n_flagged"] else {})})

            rules = {"SOFA>=2": sub["sofa_total"].fillna(0).to_numpy() >= 2, "qSOFA>=2": sub["qsofa"].fillna(0).to_numpy() >= 2,
                     "subscore=1": sub[f"sofa_{organ}"].to_numpy() == 1}
            if organ == "renal":
                rules["KDIGO creatinine"] = sub["kdigo"].fillna(False).to_numpy(bool)
            for name, flag in rules.items():
                st_c = stay_table(sub, flag, onset); r_c = summarise(st_c)
                rows.append({**base, "arm": "comparator", "rule": name, "comparator": name, **{k: r_c[k] for k in KEEP}, **boot(st_c, keys=("precision", "recall"))})
                if not r_c["n_flagged"] or not np.isfinite(r_c["recall"]) or r_c["recall"] == 0:
                    continue
                todo = []
                for arm, p in arms.items():
                    for rule, thr, hit in match(curves[arm], r_c):
                        if site == "mgb" and rule.endswith("sensitivity)"):
                            mgb_thr[organ, name] = thr
                        todo.append((arm, rule, p, thr, hit))
                if site != "mgb" and (organ, name) in mgb_thr:
                    todo.append(("transported", "PRISM (MGB threshold)", arms["transported"], mgb_thr[organ, name], True))
                for arm, rule, p, thr, hit in todo:
                    st = stay_table(sub, p >= thr, onset); r = summarise(st)
                    lo, hi = fold_ci(st, st_c) if r["n_flagged"] else (np.nan, np.nan)
                    rows.append({**base, "arm": arm, "rule": rule, "comparator": name, "threshold": thr, "attained": hit, **{k: r[k] for k in KEEP},
                                 **boot(st, keys=("precision", "recall")),
                                 "fold": r["precision"] / r_c["precision"] if r_c["precision"] else np.nan, "fold_lo": lo, "fold_hi": hi,
                                 "recall_ratio": r["recall"] / r_c["recall"]})
                    print(f"[{site}/{organ}] {rule:28s} {arm:11s} {'' if hit else 'NOT ATTAINED '}vs {name:16s} prec={r['precision']:.3f} rec={r['recall']:.3f} "
                          f"| comparator prec={r_c['precision']:.3f} rec={r_c['recall']:.3f} n={r_c['n_flagged']}", flush=True)
    if cohort:
        tag = ("" if model == "prism" else "_" + model) + ("" if horizon == 24 else f"_h{horizon}")
        out = cohort_mod.out_dir(cohort) / f"enrichment{tag}.csv"
    else:
        tag = ("" if model == "prism" else "_" + model) + ("_" + subset if subset else "")
        out = BENCH_ROOT / "results" / f"enrichment_framec_v2{tag}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="prism"); ap.add_argument("--horizon", type=int, default=24); ap.add_argument("--subset", default=None)
    ap.add_argument("--cohort", default=None, choices=sorted(cohort_mod.COHORTS))
    a = ap.parse_args()
    run(a.model, a.horizon, a.subset, a.cohort)
