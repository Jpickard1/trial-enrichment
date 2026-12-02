#!/usr/bin/env python
"""Prognostic enrichment on the Frame C benchmark grid.

Replaces the native-frame enrollment analysis (enrollment_analysis.py) with one computed entirely
on the shared benchmark grid: t_k is an instant, every feature and every comparator reads only
(t_k - 24h, t_k], and the 24h label is the same y_<organ>_24h every model in the benchmark is
scored against.  Nothing here crosses between PRISM's interval-indexed bins and the grid, so the
icu_day shift that the native path needs does not arise.

Enrollment is evaluated PER STAY, which is what the manuscript's Methods claims and what a
screening workflow actually does: a stay is enrolled at the first at-risk grid point whose
calibrated risk crosses the threshold, and that enrolment is a true positive when the organ
fails within 24h of that point.  (The published native-frame table is row-level despite the same
Methods wording; row-level numbers are emitted alongside so the two can be compared.)

Two external calibration arms are produced, because the manuscript currently uses both without
distinguishing them:
  transported : isotonic fitted on MGB out-of-fold scores, applied unchanged externally
  refit       : isotonic cross-fitted on the target site's own outcomes (an upper bound)

Out: results/enrichment_framec_matched.csv     matched-recall vs SOFA>=2 and qSOFA>=2
     results/enrichment_framec_thresholds.csv  fixed P>0.3 / 0.5 / 0.7
Run: conda run -n bench python enrichment_framec.py [--model prism] [--horizon 24]
"""
from __future__ import annotations
import argparse
import functools
import os
import numpy as np
import pandas as pd
import polars as pl
from sklearn.isotonic import IsotonicRegression
from common import BENCH_ROOT, ORGANS, SITES, N_FOLDS, SEED

N_BOOT = int(os.environ.get("N_BOOT", "1000"))   # lowered for smoke tests
BIN_H = 6
THRESHOLDS = (0.3, 0.5, 0.7)
LABEL = {"resp": "Respiratory", "cardio": "Cardiovascular", "renal": "Renal",
         "liver": "Hepatic", "coag": "Coagulation", "cns": "CNS"}


# ---------------------------------------------------------------- assembly
def load(site: str, model: str, horizon: int) -> pd.DataFrame:
    """One row per sampled grid point, with label, score and comparator flags."""
    lab = pl.read_parquet(BENCH_ROOT / "labels" / site / "labels_wide.parquet").filter(pl.col("sampled"))
    # On a root restricted to the retained rows the models were fitted on fold_bench (the frozen root's subject
    # folds; see probe_eval.load_grid); `fold` there is the full grid's own split.  Cross-fit the calibrator on
    # the model's folds.
    if "fold_bench" in lab.columns:
        lab = lab.with_columns(fold=pl.col("fold_bench").cast(lab.schema["fold"]))
    pred = pl.read_parquet(BENCH_ROOT / "preds" / model / f"{site}.parquet")
    cmp_ = pl.read_parquet(BENCH_ROOT / "sofa" / site / "comparators6h.parquet")
    ycols = [f"y_{o}_{horizon}h" for o in ORGANS]
    pcols = [f"p_{o}_{horizon}h" for o in ORGANS]
    scols = [f"sofa_{o}" for o in ORGANS]
    d = (lab.select(["subject_id", "stay_id", "k", "fold", "sofa_total"] + ycols + scols)
            .hstack(pred.select(pcols))
            .join(cmp_.select("stay_id", "k", "qsofa"), on=["stay_id", "k"], how="left"))
    return d.to_pandas()


def onset_k(df: pd.DataFrame, organ: str) -> pd.Series:
    """First grid point at which the organ is already failing, per stay."""
    f = df.loc[df[f"sofa_{organ}"] >= 2, ["stay_id", "k"]]
    return f.groupby("stay_id")["k"].min()


def calibrate(score: np.ndarray, y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Isotonic, cross-fitted on the benchmark's own stored folds.

    Using the stored fold column rather than a fresh split keeps the calibration folds and the
    model folds identical, so a score is never calibrated by a curve fitted on its own row.
    """
    p = np.full(len(score), np.nan)
    for f in range(N_FOLDS):
        te = fold == f
        tr = ~te
        if tr.sum() == 0 or te.sum() == 0 or len(np.unique(y[tr])) < 2:
            p[te] = score[te]
            continue
        iso = IsotonicRegression(out_of_bounds="clip").fit(score[tr], y[tr])
        p[te] = iso.predict(score[te])
    bad = np.isnan(p)
    p[bad] = score[bad]
    return p


# ---------------------------------------------------------------- stay-level metrics
def stay_table(sub: pd.DataFrame, flag: np.ndarray, onset: pd.Series) -> pd.DataFrame:
    """Collapse at-risk rows to one row per stay: was it flagged, when, and was that right."""
    s = sub.assign(flag=flag)
    rows_per_stay = s.groupby("stay_id").size()
    flag_rows_per_stay = s[s.flag].groupby("stay_id").size()
    tp_rows_per_stay = s[s.flag & (s.y == 1)].groupby("stay_id").size()
    pos_rows_per_stay = s[s.y == 1].groupby("stay_id").size()
    first = (s[s.flag].sort_values("k").groupby("stay_id", as_index=False).first()
               [["stay_id", "k", "y"]].rename(columns={"k": "enrol_k", "y": "enrol_y"}))
    case = s.groupby("stay_id", as_index=False)["y"].max().rename(columns={"y": "is_case"})
    subj = s.groupby("stay_id", as_index=False)["subject_id"].first()
    out = case.merge(subj, on="stay_id").merge(first, on="stay_id", how="left")
    out["flagged"] = out["enrol_k"].notna()
    # Strict: the enrolling point itself had to be a 24h-positive. A stay flagged at admission
    # that fails on day 4 is a false positive, because the prediction made at enrolment was wrong.
    out["tp"] = out["flagged"] & (out["enrol_y"] == 1)
    # Lenient: the stay deteriorated at some point. This is the quantity a trial team cares about
    # if it only needs the patient to be enrollable eventually, and it is the closer analogue of
    # the published row-level number.
    out["tp_any"] = out["flagged"] & (out["is_case"] == 1)
    out["n_rows"] = out["stay_id"].map(rows_per_stay)
    out["n_flag_rows"] = out["stay_id"].map(flag_rows_per_stay).fillna(0)
    out["n_tp_rows"] = out["stay_id"].map(tp_rows_per_stay).fillna(0)
    out["n_pos_rows"] = out["stay_id"].map(pos_rows_per_stay).fillna(0)
    out["onset_k"] = out["stay_id"].map(onset)
    lead = (out["onset_k"] - out["enrol_k"]) * BIN_H
    out["lead_h"] = lead.where(out["tp"] & (lead > 0))
    return out


def summarise(st: pd.DataFrame) -> dict:
    n_flag = int(st["flagged"].sum())
    n_tp = int(st["tp"].sum())
    n_tp_any = int(st["tp_any"].sum())
    n_case = int(st["is_case"].sum())
    prec = n_tp / n_flag if n_flag else np.nan
    rec = n_tp / n_case if n_case else np.nan
    prec_any = n_tp_any / n_flag if n_flag else np.nan
    rec_any = n_tp_any / n_case if n_case else np.nan
    fr, tr, pr = st["n_flag_rows"].sum(), st["n_tp_rows"].sum(), st["n_pos_rows"].sum()
    lead = st["lead_h"].dropna().to_numpy()
    return dict(n_stays=len(st), n_cases=n_case, base_rate=n_case / len(st) if len(st) else np.nan,
                n_flagged=n_flag, n_tp=n_tp, precision=prec, recall=rec,
                precision_stay_any=prec_any, recall_stay_any=rec_any,
                precision_row=(tr / fr if fr else np.nan), recall_row=(tr / pr if pr else np.nan),
                n_rows=int(st["n_rows"].sum()), n_flagged_rows=int(fr),
                nns=(1 / prec if prec else np.nan),
                lead_median_h=float(np.median(lead)) if lead.size else np.nan,
                frac_lead_ge6=float((lead >= 6).mean()) if lead.size else np.nan,
                frac_lead_ge12=float((lead >= 12).mean()) if lead.size else np.nan,
                frac_lead_ge24=float((lead >= 24).mean()) if lead.size else np.nan)


_RATIO = {"precision": ("tp", "flagged"), "recall": ("tp", "is_case"),
          "precision_stay_any": ("tp_any", "flagged"), "precision_row": ("n_tp_rows", "n_flag_rows")}


@functools.lru_cache(maxsize=2)
def _counts(n_subj: int, n_boot: int, seed: int) -> np.ndarray:
    """Replicate x subject multiplicities; the stream is consumed as n_boot successive draws of n_subj."""
    rng = np.random.default_rng(seed)
    cnt = np.empty((n_boot, n_subj), dtype=np.float64)
    for b in range(n_boot):
        cnt[b] = np.bincount(rng.integers(0, n_subj, n_subj), minlength=n_subj)
    return cnt


def boot(st: pd.DataFrame, keys=("precision", "recall", "precision_stay_any", "precision_row"), n_boot=N_BOOT, seed=SEED) -> dict:
    """Subject-level cluster bootstrap over the stay table.

    Every statistic is a ratio of two sums over stays (summarise), so a replicate needs only the
    per-subject sums of the resampled subjects.  The subjects are drawn exactly as the earlier
    version drew them (which rebuilt the stay table of each replicate and called summarise), so
    the intervals are unchanged; the cost no longer grows with the number of rows.
    """
    uniq, inv = np.unique(st["subject_id"].to_numpy(), return_inverse=True)
    cols = sorted({c for k in keys for c in _RATIO[k]})
    S = np.zeros((len(uniq), len(cols)))
    np.add.at(S, inv, st[cols].to_numpy(dtype=float))
    ci = {c: i for i, c in enumerate(cols)}
    tot = _counts(len(uniq), n_boot, seed) @ S               # replicate x column sums
    acc = {}
    for k in keys:
        num, den = tot[:, ci[_RATIO[k][0]]], tot[:, ci[_RATIO[k][1]]]
        with np.errstate(divide="ignore", invalid="ignore"):
            acc[k] = np.where(den != 0, num / den, np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN slices when a cell never flags
            return {f"{k}_{s}": float(np.nanpercentile(acc[k], q))
                    for k in keys for s, q in (("lo", 2.5), ("hi", 97.5))}


def boot_reference(st: pd.DataFrame, keys=("precision", "recall", "precision_stay_any", "precision_row"), n_boot=N_BOOT, seed=SEED) -> dict:
    """The earlier implementation of boot(), kept to check the fast one against (selftest below)."""
    rng = np.random.default_rng(seed)
    subj = st["subject_id"].to_numpy()
    uniq, inv = np.unique(subj, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    acc = {k: [] for k in keys}
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([order[bounds[i]:bounds[i + 1]] for i in pick])
        r = summarise(st.iloc[idx])
        for k in keys:
            acc[k].append(r[k])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {f"{k}_{s}": float(np.nanpercentile(acc[k], q)) for k in keys for s, q in (("lo", 2.5), ("hi", 97.5))}


def recall_matched_threshold(sub: pd.DataFrame, p: np.ndarray, onset: pd.Series,
                             target_recall: float) -> float:
    """Lowest threshold whose stay-level recall is at least the comparator's.

    Searched over stay-level recall rather than row-level, because the enrolment unit is the stay
    and the two are not monotone in each other.
    """
    if not np.isfinite(target_recall):
        return np.inf
    cand = np.unique(np.quantile(p, np.linspace(0, 1, 401)))
    lo, hi = 0, len(cand) - 1
    best = cand[0]
    while lo <= hi:                       # recall is non-increasing in the threshold
        mid = (lo + hi) // 2
        r = summarise(stay_table(sub, p >= cand[mid], onset))["recall"]
        if np.isfinite(r) and r >= target_recall:
            best = cand[mid]
            lo = mid + 1
        else:
            hi = mid - 1
    return float(best)


# ---------------------------------------------------------------- driver
def run(model: str, horizon: int) -> None:
    matched, thresh = [], []
    mgb_iso: dict[str, IsotonicRegression] = {}

    for site in SITES:
        d = load(site, model, horizon)
        for organ in ORGANS:
            y_col, p_col = f"y_{organ}_{horizon}h", f"p_{organ}_{horizon}h"
            sub = d[d[y_col].notna() & d[p_col].notna()].copy()
            if sub.empty or sub[y_col].sum() < 20:
                print(f"[{site}/{organ}] skipped (n_pos={int(sub[y_col].sum()) if len(sub) else 0})")
                continue
            sub = sub.rename(columns={y_col: "y"})
            sub["y"] = sub["y"].astype(int)
            onset = onset_k(d, organ)
            raw = sub[p_col].to_numpy(float)

            arms = {}
            if site == "mgb":
                cal = calibrate(raw, sub["y"].to_numpy(), sub["fold"].to_numpy())
                iso = IsotonicRegression(out_of_bounds="clip").fit(raw, sub["y"].to_numpy())
                mgb_iso[organ] = iso
                arms["oof"] = cal
            else:
                if organ in mgb_iso:
                    arms["transported"] = mgb_iso[organ].predict(raw)
                arms["refit"] = calibrate(raw, sub["y"].to_numpy(),
                                          np.arange(len(sub)) % N_FOLDS)

            sofa_flag = (sub["sofa_total"].fillna(0).to_numpy() >= 2)
            qsofa_flag = (sub["qsofa"].fillna(0).to_numpy() >= 2)
            st_sofa = stay_table(sub, sofa_flag, onset)
            st_qsofa = stay_table(sub, qsofa_flag, onset)
            r_sofa, r_qsofa = summarise(st_sofa), summarise(st_qsofa)
            base = dict(site=site, organ=organ, organ_label=LABEL[organ], horizon_h=horizon,
                        model=model)

            for name, r, st in (("SOFA>=2", r_sofa, st_sofa), ("qSOFA>=2", r_qsofa, st_qsofa)):
                matched.append({**base, "arm": "comparator", "rule": name, "calibration": "none",
                                **r, **boot(st)})

            for arm, p in arms.items():
                thr = recall_matched_threshold(sub, p, onset, r_sofa["recall"])
                st = stay_table(sub, p >= thr, onset)
                r = summarise(st)
                matched.append({**base, "arm": arm, "rule": "PRISM (SOFA-matched recall)",
                                "calibration": arm, "threshold": thr, **r, **boot(st),
                                "fold_vs_sofa": r["precision"] / r_sofa["precision"] if r_sofa["precision"] else np.nan,
                                "fold_vs_qsofa": r["precision"] / r_qsofa["precision"] if r_qsofa["precision"] else np.nan,
                                "enrichment": r["precision"] / r["base_rate"] if r["base_rate"] else np.nan})

                for t in THRESHOLDS:
                    st_t = stay_table(sub, p >= t, onset)
                    r_t = summarise(st_t)
                    thresh.append({**base, "arm": arm, "calibration": arm, "threshold": t, **r_t,
                                   **boot(st_t),
                                   "enrichment": r_t["precision"] / r_t["base_rate"] if r_t["base_rate"] else np.nan,
                                   "fold_vs_sofa": r_t["precision"] / r_sofa["precision"] if r_sofa["precision"] else np.nan,
                                   "nns_per_1000_events": (1000 / r_t["precision"]) if r_t["precision"] else np.nan,
                                   "sofa_precision": r_sofa["precision"], "sofa_recall": r_sofa["recall"]})
                print(f"[{site}/{organ}/{arm}] matched thr={thr:.4f} prec={r['precision']:.3f} "
                      f"rec={r['recall']:.3f} vs SOFA prec={r_sofa['precision']:.3f}", flush=True)

    out = BENCH_ROOT / "results"
    pd.DataFrame(matched).to_csv(out / "enrichment_framec_matched.csv", index=False)
    pd.DataFrame(thresh).to_csv(out / "enrichment_framec_thresholds.csv", index=False)
    print(f"\nwrote {out/'enrichment_framec_matched.csv'} ({len(matched)} rows)")
    print(f"wrote {out/'enrichment_framec_thresholds.csv'} ({len(thresh)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="prism")
    ap.add_argument("--horizon", type=int, default=24)
    a = ap.parse_args()
    run(a.model, a.horizon)
