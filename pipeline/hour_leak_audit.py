#!/usr/bin/env python
"""Hour-bin leak audit: how often the uncorrected cut let a token model see the future.

The MEDS views stamp vitals, ventilation and medications at the START of their clock hour
(tables_to_meds.hour_bin), so cutting the stream at `time <= prediction_time` admits every event
of the prediction time's hour, up to 59 minutes after it.  For each benchmark row (load_grid,
uncorrected prediction_time; BENCH_FLOOR_HOUR must be unset) this flags whether the harmonized
tables hold such an event: a vasopressor start, a mean blood pressure, or a GCS total in the same
clock hour and strictly after prediction_time.  The leak's share is reported among at-risk,
positive and negative rows of the 6-hour task each event bears on (cardiovascular: vasopressor,
MBP; neurologic: GCS).  This is the computation behind the draft's 17.7% / 11.3% / 14.2% (frozen
root, 2026-10-07); it was run ad hoc then and is recorded here.

Out: BENCH_ROOT/results/hour_leak_audit.csv, one row per site x (task, event):
  site, task, event, n, n_pos, n_neg, k_all, k_pos, k_neg (rows showing the leak), share_all, share_pos, share_neg,
  rows, share_on_hour, median_min_past_hour
Refuses to overwrite an existing --out unless --force.

Run: BENCH_ROOT=... python hour_leak_audit.py [--out PATH] [--force]
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
import polars as pl
from common import BENCH_ROOT, SITES
from probe_eval import load_grid

EVENTS = [("y_cardio_6h", "vasopressor", "medications", pl.col("category") == "vasopressor"),
          ("y_cardio_6h", "mbp", "vitals", pl.col("concept") == "mbp"),
          ("y_cns_6h", "gcs_total", "vitals", pl.col("concept") == "gcs_total")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=BENCH_ROOT / "results" / "hour_leak_audit.csv")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if os.environ.get("BENCH_FLOOR_HOUR", "") == "1":
        sys.exit("[hour_leak_audit] unset BENCH_FLOOR_HOUR: the audit measures the uncorrected cut")
    if a.out.exists() and not a.force:
        sys.exit(f"[hour_leak_audit] refusing to overwrite {a.out} (pass --force)")
    rows = []
    for site in SITES:
        g = load_grid(site).select("subject_id", "stay_id", "k", "prediction_time", "y_cardio_6h", "y_cns_6h")
        g = g.with_columns(hr=pl.col("prediction_time").dt.truncate("1h"))
        gap = (g["prediction_time"] - g["hr"]).dt.total_minutes()
        subs = g["subject_id"].unique().implode()
        for y, name, tbl, flt in EVENTS:
            ev = (pl.read_parquet(BENCH_ROOT / "harmonized" / site / f"{tbl}.parquet").filter(flt).select("subject_id", "time")
                    .filter(pl.col("subject_id").is_in(subs)).with_columns(hr=pl.col("time").dt.truncate("1h")))
            hit = (g.select("subject_id", "stay_id", "k", "prediction_time", "hr").join(ev, on=["subject_id", "hr"])
                     .filter(pl.col("time") > pl.col("prediction_time")).select("stay_id", "k").unique().with_columns(leak=pl.lit(True)))
            d = g.filter(pl.col(y).is_not_null()).join(hit, on=["stay_id", "k"], how="left").with_columns(pl.col("leak").fill_null(False))
            pos, neg = d.filter(pl.col(y) == 1), d.filter(pl.col(y) == 0)
            rows.append(dict(site=site, task=y.removeprefix("y_"), event=name, n=d.height, n_pos=pos.height, n_neg=neg.height,
                             k_all=int(d["leak"].sum()), k_pos=int(pos["leak"].sum()), k_neg=int(neg["leak"].sum()),
                             share_all=d["leak"].mean(), share_pos=pos["leak"].mean(), share_neg=neg["leak"].mean(),
                             rows=g.height, share_on_hour=float((gap == 0).mean()), median_min_past_hour=float(gap.median())))
            r = rows[-1]
            print(f"[{site}] {r['task']} {name}: at-risk {r['n']} pos {r['n_pos']}  leak pos {r['k_pos']}/{r['n_pos']}={r['share_pos']:.4f} "
                  f"neg {r['k_neg']}/{r['n_neg']}={r['share_neg']:.4f}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(a.out, float_precision=6)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
