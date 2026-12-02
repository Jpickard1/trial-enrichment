#!/usr/bin/env python
"""Cardiovascular discrimination and calibration with phenylephrine-only events set aside.

The cardiovascular sub-score scores phenylephrine and has no minimum infusion duration, so brief or
procedural phenylephrine drips can count as dysfunction.  This asks how much of the cardiovascular
result, and of its site differences, they account for.

A positive row is set aside when every grid point in its label window (t_k, t_k + h] at which the
sub-score reaches 2 is phenylephrine-only (phenylephrine recorded in that point's 24 h window and no
other vasoactive agent).  Negatives and positives with any other agent are kept.  Same full-grid
models and rows as the paper; nothing is refitted.

Calibration: MGB scores are cross-fitted isotonic (as in the paper); external scores use the isotonic
map fitted on all MGB rows, carried over unchanged.  Reported: observed event rate, mean calibrated
risk, and expected calibration error over ten equal-width bins.

Out: BENCH_ROOT/results/cardio_phenylephrine_sensitivity.csv
Run: BENCH_ROOT=/data/nguyenha/bfm/mgb_bench_v2_full python cardio_phenylephrine_sensitivity.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import polars as pl
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from common import BENCH_ROOT, SEED
from enrichment_framec import load, calibrate

AGENTS = ["norepinephrine", "epinephrine", "dopamine", "dobutamine", "vasopressin", "milrinone"]
N_BOOT = 200


def phen_flags(site: str) -> pd.DataFrame:
    s = pl.read_parquet(BENCH_ROOT / "sofa" / site / "sofa6h.parquet",
                        columns=["stay_id", "k", "sofa_cardio", "vaso_phenylephrine"] + [f"vaso_{a}" for a in AGENTS])
    pos = pl.col("sofa_cardio") >= 2
    phen_only = pos & pl.col("vaso_phenylephrine").is_not_null() & pl.all_horizontal([pl.col(f"vaso_{a}").is_null() for a in AGENTS])
    return s.select("stay_id", "k", other_pos=(pos & ~phen_only).fill_null(False)).to_pandas()


def ece(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    out = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return out


def boot_auc(y, p, subj, seed=SEED):
    u, inv = np.unique(subj, return_inverse=True)
    rows = [np.flatnonzero(inv == i) for i in range(len(u))]
    rng = np.random.default_rng(seed); out = []
    for _ in range(N_BOOT):
        take = np.concatenate([rows[i] for i in rng.integers(0, len(u), len(u))])
        if y[take].min() != y[take].max():
            out.append(roc_auc_score(y[take], p[take]))
    return np.percentile(out, [2.5, 97.5])


def main():
    rows, iso = [], {}
    for horizon in (6, 24):
        n_ahead = horizon // 6
        for site in ("mgb", "mimic", "eicu"):
            d = load(site, "prism", horizon)
            y_col, p_col = f"y_cardio_{horizon}h", f"p_cardio_{horizon}h"
            d = d[d[y_col].notna() & d[p_col].notna()].copy()
            f = phen_flags(site).sort_values(["stay_id", "k"])
            # any non-phenylephrine-only positive grid point among k+1 .. k+n_ahead
            g = f.groupby("stay_id")["other_pos"]
            ahead = sum(g.shift(-j).fillna(False).astype(bool) for j in range(1, n_ahead + 1)) > 0
            f["other_ahead"] = ahead.to_numpy()
            d = d.merge(f[["stay_id", "k", "other_ahead"]], on=["stay_id", "k"], how="left")
            y = d[y_col].to_numpy(int); raw = d[p_col].to_numpy(float)
            if site == "mgb":
                cal = calibrate(raw, y, d["fold"].to_numpy())
                iso[horizon] = IsotonicRegression(out_of_bounds="clip").fit(raw, y)
            else:
                cal = iso[horizon].predict(raw)
            drop = (y == 1) & ~d["other_ahead"].fillna(False).to_numpy(bool)
            for arm, keep in (("all", np.ones(len(d), bool)), ("phenylephrine-only events set aside", ~drop)):
                yy, pp, cc, ss = y[keep], raw[keep], cal[keep], d["subject_id"].to_numpy()[keep]
                lo, hi = boot_auc(yy, pp, ss)
                rows.append(dict(site=site, horizon_h=horizon, arm=arm, n=int(keep.sum()), n_pos=int(yy.sum()),
                                 share_pos_set_aside=float(drop.sum() / max(y.sum(), 1)),
                                 auroc=roc_auc_score(yy, pp), auroc_lo=lo, auroc_hi=hi,
                                 observed=float(yy.mean()), mean_pred=float(cc.mean()), ece=ece(yy, cc)))
                r = rows[-1]
                print(f"[{site} {horizon}h] {arm:36s} n_pos={r['n_pos']:6d} AUROC={r['auroc']:.3f} [{lo:.3f},{hi:.3f}] "
                      f"obs={r['observed']:.3f} pred={r['mean_pred']:.3f} ECE={r['ece']:.3f} (set aside {r['share_pos_set_aside']:.1%} of positives)", flush=True)
    out = BENCH_ROOT / "results" / "cardio_phenylephrine_sensitivity.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
