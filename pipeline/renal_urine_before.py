#!/usr/bin/env python
"""Renal 6 h positive rate under the urine-output rules that preceded the creatinine-only label.

One reproducible "before" figure for the paper.  Three renal rules are scored on the same SOFA grid
and passed through the same label logic as make_labels.py (at risk if the renal score at t_k is
observed and < 2 and k+1 exists; cumulative; LABEL_CENSOR=negative):

  creatinine_only   the current label (sofa6h.py).
  prefix_archived   the rule the pipeline used before the 2026-08-24 fix, recovered by matching the
                    archived labels (BENCH_ROOT_OLD/labels_pre_renalfix/mgb_labels_wide.parquet):
                    renal = max(creatinine score, urine score), urine score from the 24 h rolling
                    sum of charted urine (< 200 mL -> 4, < 500 mL -> 3), applied only when the
                    window lies fully inside the ICU stay (k >= 4), creatinine alone before that.
                    This reproduces the archived sofa_renal on every row (--check-archive).
  uo_6h_bin         the mL/24 h thresholds applied to a 6 h sum: the urine charted in
                    (t_k - 6 h, t_k] is compared with 200 / 500 mL directly.  This is the literal
                    "24 h thresholds on a 6 h bin" artifact; it was never what the stored labels used.

Out: BENCH_ROOT/results/renal_before_after.csv
Run: python renal_urine_before.py mgb [--check-archive /data/nguyenha/bfm/mgb_bench]
"""
from __future__ import annotations
import argparse
import pandas as pd
import polars as pl
from common import BENCH_ROOT, HORIZONS_H, GRID_STEP_H, DYSFUNCTION_THRESHOLD as THR
from sofa6h import _binned, _window

C = pl.col("creatinine")
CREAT = pl.when(C.is_null()).then(None).when(C >= 5).then(4).when(C >= 3.5).then(3).when(C >= 2).then(2).when(C >= 1.2).then(1).otherwise(0)


def uo_score(col: str) -> pl.Expr:
    u = pl.col(col)
    return pl.when(u.is_null()).then(None).when(u < 200).then(4).when(u < 500).then(3).otherwise(0)


def main(site: str, archive: str | None) -> None:
    hd = BENCH_ROOT / "harmonized" / site
    s = pl.read_parquet(BENCH_ROOT / "sofa" / site / "sofa6h.parquet").sort("stay_id", "k")
    icu = pl.read_parquet(hd / "icustays.parquet").filter(pl.col("outtime") > pl.col("intime"))
    uo = pl.scan_parquet(hd / "vitals.parquet").filter(pl.col("concept") == "urine_output").select("subject_id", "time", "value")
    agg = _binned(uo, icu, "value", [pl.col("value").sum().alias("urine_output")])
    uo6 = _window(agg, s.select("subject_id", "stay_id", "k"), "urine_output", "sum", win=1).rename({"urine_output": "urine_6h"})
    s = s.join(uo6, on=["stay_id", "k"], how="left")
    s = s.with_columns(
        renal_creatinine_only=CREAT.cast(pl.Float64),
        renal_prefix_archived=pl.when(pl.col("k") >= 24 // GRID_STEP_H).then(pl.max_horizontal(CREAT, uo_score("urine_output"))).otherwise(CREAT).cast(pl.Float64),
        renal_uo_6h_bin=pl.max_horizontal(CREAT, uo_score("urine_6h")).cast(pl.Float64),
        kmax=pl.col("k").max().over("stay_id"))
    assert s["renal_creatinine_only"].eq_missing(s["sofa_renal"]).all()
    if archive:
        old = pl.read_parquet(f"{archive}/labels_pre_renalfix/{site}_labels_wide.parquet").select("stay_id", "k", old="sofa_renal", old_y6="y_renal_6h")
        j = old.join(s.select("stay_id", "k", "renal_prefix_archived"), on=["stay_id", "k"], how="inner")
        print(f"[{site}] archived pre-fix sofa_renal reproduced by prefix_archived on {int(j['old'].eq_missing(j['renal_prefix_archived']).sum()):,} of {j.height:,} rows; "
              f"archived y_renal_6h: n={old['old_y6'].is_not_null().sum():,} rate={old['old_y6'].mean():.4f}")
    samp = pl.read_parquet(BENCH_ROOT / "labels" / site / "labels_wide.parquet", columns=["subject_id", "sampled"]).filter(pl.col("sampled"))["subject_id"].unique()
    rows = []
    for rule in ("creatinine_only", "prefix_archived", "uo_6h_bin"):
        c = pl.col(f"renal_{rule}")
        at_risk = c.is_not_null() & (c < THR) & (pl.col("k") + 1 <= pl.col("kmax"))
        ys = []
        for h in HORIZONS_H:
            fut = pl.max_horizontal([c.shift(-j).over("stay_id") for j in range(1, h // GRID_STEP_H + 1)])
            ys.append(pl.when(at_risk & fut.is_not_null()).then((fut >= THR).cast(pl.Int8)).otherwise(None).alias(f"y_{h}"))
        d = s.select("subject_id", (c >= THR).alias("ge2"), *ys)
        for scope, dd in (("all grid rows", d), ("sampled subjects", d.filter(pl.col("subject_id").is_in(samp.implode())))):
            for h in (6, 24, 72):
                y = dd[f"y_{h}"]
                rows.append(dict(site=site, rule=rule, scope=scope, horizon_h=h, at_risk=int(y.is_not_null().sum()), positives=int(y.sum()),
                                 positive_rate_pct=100 * y.mean(), pct_grid_points_renal_ge2=100 * dd["ge2"].mean()))
    df = pd.DataFrame(rows)
    out = BENCH_ROOT / "results"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "renal_before_after.csv", index=False, float_format="%.4f")
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("site"); ap.add_argument("--check-archive")
    a = ap.parse_args(); main(a.site, a.check_archive)
