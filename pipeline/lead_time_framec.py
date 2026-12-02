#!/usr/bin/env python
"""How early can PRISM tell which stays will develop organ dysfunction?  Frame C full grid.

The enrichment analysis scores each horizon against its own label, so a 72 h model and a 6 h
model are never asked the same question.  Here every horizon model is asked one question: will
this stay go on to organ dysfunction (sub-score >= 2) at all, and how long before onset does the
model say so?  Two views, each at a matched standard metric so the horizons are comparable.

Rows and stays (per site x organ; identical for every horizon model):
  eligible row  sub-score observed and < 2, at risk for at least one horizon (y_<o>_<h>h non-null
                for some h; this carries make_labels' end-of-stay and respiratory exclusions),
                and before the stay's first onset
  onset         first grid point with sub-score >= 2 (enrichment_framec.onset_k)
  case          a stay with an eligible row before its onset
  control       a stay whose sub-score never reaches 2 on the grid
  Stays that fail before any eligible row (failing on arrival) drop out.  A row without a score
  (about 0.1% at MGB) never flags and is left out of the AUROC.

1. Discrimination by time before onset.  For lead j = 1..12 bins (6..72 h), the case's score at
   grid point onset - j (when that point is eligible) against every eligible row of every
   control stay.  AUROC with a case-subject bootstrap; the control distribution (~10^5-10^6 rows)
   is held fixed.
2. Stay-level early warning at matched specificity.  A stay is flagged at its first eligible row
   with p >= c.  Specificity is the share of control stays never flagged, so c at specificity s is
   the s-quantile of the per-control-stay maximum score.  Reported: sensitivity (cases flagged
   before onset), PPV among flagged stays, and lead = (onset - first flag) x 6 h.  Lead is known
   only to the 6 h bin: a lead of 6 h means onset fell in (t, t + 6 h].  Operating points: fixed
   specificity 0.90 and 0.95, and specificity matched to the organ's early-dysfunction band and
   to total SOFA >= 2 (whose own stay-level numbers are emitted as reference rows).  External
   sites get two thresholds: matched on the site's own control stays ("site"), and the MGB
   threshold applied unchanged ("mgb_threshold"), which uses no target-site outcome.

Out: BENCH_ROOT/results/lead_time_auroc_by_lead.csv
     BENCH_ROOT/results/lead_time_matched_spec.csv
Run: BENCH_ROOT=/data/nguyenha/bfm/mgb_bench_v2_full python lead_time_framec.py [--sites mgb ...]
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import polars as pl

from common import BENCH_ROOT, HORIZONS_H, ORGANS, SEED, SITES

BIN_H = 6
MAX_LEAD_BINS = 12                     # 72 h
SPECS = (0.90, 0.95)
N_BOOT = int(os.environ.get("N_BOOT", "500"))
MIN_CASES = 30                         # AUROC on fewer cases at a lead is not reported


def load(site: str, organ: str) -> pd.DataFrame:
    """Eligible rows of one site x organ with every horizon's score, the rules, and onset."""
    lab = pl.read_parquet(BENCH_ROOT / "labels" / site / "labels_wide.parquet").filter(pl.col("sampled"))
    pred = pl.read_parquet(BENCH_ROOT / "preds" / "prism" / f"{site}.parquet")
    if pred.height != lab.height or not (pred["stay_id"] == lab["stay_id"]).all():
        raise ValueError(f"{site}: preds are not row-aligned with the sampled labels")
    s = f"sofa_{organ}"
    ycols = [f"y_{organ}_{h}h" for h in HORIZONS_H]
    pcols = [f"p_{organ}_{h}h" for h in HORIZONS_H]
    d = lab.select(["subject_id", "stay_id", "k", "sofa_total", s] + ycols).hstack(pred.select(pcols))
    onset = d.filter(pl.col(s) >= 2).group_by("stay_id").agg(onset_k=pl.col("k").min())
    d = (d.join(onset, on="stay_id", how="left")
          .filter(pl.any_horizontal([pl.col(c).is_not_null() for c in ycols])
                  & (pl.col(s) < 2) & (pl.col("onset_k").is_null() | (pl.col("k") < pl.col("onset_k"))))
          .with_columns(case=pl.col("onset_k").is_not_null(),
                        rule_band=pl.col(s) == 1,
                        rule_sofa=pl.col("sofa_total").fill_null(0) >= 2)
          .sort(["stay_id", "k"]))
    return d.drop(ycols).to_pandas()


# ---------------------------------------------------------------- 1. AUROC by lead
def auroc_by_lead(d: pd.DataFrame, pcol: str, rng: np.random.Generator) -> list[dict]:
    ctrl = d.loc[~d.case, pcol].to_numpy(float)
    ctrl = np.sort(ctrl[~np.isnan(ctrl)])
    cases = d[d.case & d[pcol].notna()]
    lead = cases.onset_k - cases.k
    out = []
    for j in range(1, MAX_LEAD_BINS + 1):
        c = cases[lead == j]
        if len(c) < MIN_CASES:
            continue
        x = c[pcol].to_numpy(float)
        # Mann-Whitney U per case: share of control rows below, ties counted half.
        u = (np.searchsorted(ctrl, x, "left") + np.searchsorted(ctrl, x, "right")) / (2 * ctrl.size)
        subj = c.subject_id.to_numpy()
        _, inv = np.unique(subj, return_inverse=True)
        su, sn = np.bincount(inv, u), np.bincount(inv)
        n_s = su.size
        bs = np.empty(N_BOOT)
        for b in range(N_BOOT):
            w = np.bincount(rng.integers(0, n_s, n_s), minlength=n_s)
            bs[b] = (w @ su) / (w @ sn)
        out.append(dict(lead_h=j * BIN_H, n_cases=len(c), n_ctrl_rows=ctrl.size, auroc=float(u.mean()),
                        auroc_lo=float(np.quantile(bs, 0.025)), auroc_hi=float(np.quantile(bs, 0.975))))
    return out


# ---------------------------------------------------------------- 2. stay-level early warning
def stay_max(d: pd.DataFrame, col: str) -> pd.Series:
    """Per-stay maximum score; a stay with no scored row cannot be flagged, so it gets -inf."""
    return d.groupby("stay_id", sort=False)[col].max().fillna(-np.inf)


def first_flag(d: pd.DataFrame, flag: np.ndarray) -> pd.Series:
    """First flagged eligible grid point per stay (stays never flagged are absent)."""
    return d.loc[flag].groupby("stay_id", sort=False)["k"].min()


def _wquant(x: np.ndarray, w: np.ndarray, q: float) -> float:
    """Weighted quantile of ``x`` (lower value at ties of the cumulative weight)."""
    if x.size == 0 or w.sum() == 0:
        return np.nan
    o = np.argsort(x, kind="stable")
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, q * cw[-1])])


def _stats(case, flagged, lead, obs, w) -> dict:
    """Stay-level warning metrics with stay weights ``w`` (1 for the point estimate)."""
    wc, wn = w * case, w * ~case
    fl = case & flagged
    r = dict(specificity=1 - (wn * flagged).sum() / wn.sum(), sensitivity=(wc * flagged).sum() / wc.sum(),
             ppv=(wc * flagged).sum() / max((w * flagged).sum(), 1))
    lw, lv = w[fl], lead[fl]
    r.update(lead_median_h=_wquant(lv, lw, .5), lead_q1_h=_wquant(lv, lw, .25), lead_q3_h=_wquant(lv, lw, .75))
    for x in (12, 24, 48):
        r[f"frac_lead_ge{x}"] = (lw * (lv >= x)).sum() / lw.sum() if lw.sum() else np.nan
        # Early-warning sensitivity: cases flagged >= x h ahead, among cases observed >= x h before onset.
        el = case & (obs >= x)
        r[f"sens_ge{x}"] = (w[el] * (fl[el] & (lead[el] >= x))).sum() / w[el].sum() if w[el].sum() else np.nan
    return r


def warn_point(d: pd.DataFrame, stays: pd.DataFrame, flag: np.ndarray, rng: np.random.Generator) -> dict:
    """Specificity, sensitivity, PPV and lead of enrolling on ``flag``, with subject-bootstrap CIs."""
    fk = stays.index.map(first_flag(d, flag)).to_numpy(float)
    case = stays.case.to_numpy(bool)
    flagged = ~np.isnan(fk)
    onset = stays.onset_k.to_numpy(float)
    lead = np.where(case & flagged, (onset - fk) * BIN_H, np.nan)
    obs = np.where(case, (onset - stays.k0.to_numpy(float)) * BIN_H, np.nan)    # longest lead possible
    point = _stats(case, flagged, lead, obs, np.ones(case.size))
    _, inv = np.unique(stays.subject_id.to_numpy(), return_inverse=True)
    n_s = inv.max() + 1
    keys = ["sensitivity", "ppv", "lead_median_h", "frac_lead_ge24", "sens_ge24"]
    bs = {k: np.empty(N_BOOT) for k in keys}
    for b in range(N_BOOT):
        w = np.bincount(rng.integers(0, n_s, n_s), minlength=n_s)[inv].astype(float)
        r = _stats(case, flagged, lead, obs, w)
        for k in keys:
            bs[k][b] = r[k]
    for k in keys:
        point[f"{k}_lo"], point[f"{k}_hi"] = np.nanquantile(bs[k], [0.025, 0.975])
    point.update(n_cases=int(case.sum()), n_ctrl=int((~case).sum()), n_flagged=int(flagged.sum()))
    return point


def threshold_at_spec(d: pd.DataFrame, pcol: str, spec: float) -> float:
    m = stay_max(d[~d.case], pcol).to_numpy(float)
    # Smallest c with share(max >= c) <= 1 - spec: just above the spec-quantile of the maxima.
    return float(np.nextafter(np.quantile(m, spec, method="higher"), np.inf))


def stays_of(d: pd.DataFrame) -> pd.DataFrame:
    return d.groupby("stay_id", sort=False).agg(subject_id=("subject_id", "first"), case=("case", "first"),
                                                onset_k=("onset_k", "first"), k0=("k", "min"))


def main(sites: list[str]) -> None:
    rng = np.random.default_rng(SEED)
    res = BENCH_ROOT / "results"
    auc_rows, warn_rows = [], []
    mgb_thr: dict[tuple, float] = {}
    for site in ["mgb"] + [s for s in sites if s != "mgb"]:        # MGB first: its thresholds transport
        for organ in ORGANS:
            d = load(site, organ)
            stays = stays_of(d)
            base = dict(site=site, organ=organ)
            print(f"{site}/{organ}: {len(d):,} rows, {int(stays.case.sum()):,} cases, {int((~stays.case).sum()):,} controls", flush=True)
            rule_pts = {}
            for rule in ("rule_band", "rule_sofa"):
                rp = warn_point(d, stays, d[rule].to_numpy(bool), rng)
                rule_pts[rule] = rp["specificity"]
                warn_rows.append(dict(base, horizon_h=np.nan, model=rule, op="rule", threshold_arm="rule", threshold=np.nan, **rp))
            for h in HORIZONS_H:
                pcol = f"p_{organ}_{h}h"
                if site in sites:
                    for r in auroc_by_lead(d, pcol, rng):
                        auc_rows.append(dict(base, horizon_h=h, **r))
                ops = {f"spec{int(s * 100)}": s for s in SPECS}
                ops.update({f"match_{k}": v for k, v in rule_pts.items()})
                for op, spec in ops.items():
                    c = threshold_at_spec(d, pcol, spec)
                    if site == "mgb":
                        mgb_thr[(organ, h, op)] = c
                    if site in sites:
                        warn_rows.append(dict(base, horizon_h=h, model="prism", op=op, threshold_arm="site", threshold=c,
                                              target_spec=spec, **warn_point(d, stays, d[pcol].to_numpy() >= c, rng)))
                    if site != "mgb" and site in sites:
                        c0 = mgb_thr[(organ, h, op)]
                        warn_rows.append(dict(base, horizon_h=h, model="prism", op=op, threshold_arm="mgb_threshold",
                                              threshold=c0, target_spec=spec, **warn_point(d, stays, d[pcol].to_numpy() >= c0, rng)))
            pd.DataFrame(auc_rows).to_csv(res / "lead_time_auroc_by_lead.csv", index=False)
            pd.DataFrame(warn_rows).to_csv(res / "lead_time_matched_spec.csv", index=False)
    print(f"wrote {res/'lead_time_auroc_by_lead.csv'} and {res/'lead_time_matched_spec.csv'} (BENCH_ROOT={BENCH_ROOT})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sites", nargs="+", default=SITES, choices=SITES)
    main(ap.parse_args().sites)
