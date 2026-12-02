#!/usr/bin/env python
"""Per-task metrics of stored predictions on a cohort's rows (performance grids, benchmark rows).

Identical to metrics.py in every respect but the rows: AUROC, AUPRC, Brier, and sensitivity and
specificity at the Youden threshold, each with a 1,000-replicate subject-level cluster bootstrap
(Youden re-estimated inside each replicate).  Nothing is refitted.

Out: <cohort dir>/metrics.csv   model, site, task, organ, horizon, n, n_subjects, n_pos, ... + CIs
     Existing rows of other models are kept, so models can be (re)scored one at a time.
Run: conda run -n bench python cohort_metrics.py --cohort sepsis --models prism lab_baseline [--jobs 8]
"""
from __future__ import annotations
import argparse
import pandas as pd
import polars as pl
from joblib import Parallel, delayed
from common import BENCH_ROOT, SEED
from cohort import sites, out_dir, row_flags
from metrics import _one_task, N_BOOT
from probe_eval import TASKS, load_grid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True); ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    jobs = []
    for site in sites(a.cohort):
        g = load_grid(site).join(row_flags(site, a.cohort), on=["stay_id", "k"], how="left")
        for m in a.models:
            p = BENCH_ROOT / "preds" / m / f"{site}.parquet"
            if not p.exists():
                print(f"[skip] no predictions for {m}/{site}"); continue
            pr = pl.read_parquet(p)
            tasks = [t for t in TASKS if f"p_{t}" in pr.columns]
            df = (g.select(["subject_id", "stay_id", "prediction_time", "keep"] + [f"y_{t}" for t in tasks])
                   .join(pr.select(["subject_id", "stay_id", "prediction_time"] + [f"p_{t}" for t in tasks]),
                         on=["subject_id", "stay_id", "prediction_time"], how="inner").filter(pl.col("keep")))
            jobs += [(m, site, t, i, df.select("subject_id", f"y_{t}", f"p_{t}")) for i, t in enumerate(tasks)]
    res = Parallel(n_jobs=a.jobs)(delayed(_one_task)(t, d, N_BOOT, SEED + i) for _, _, t, i, d in jobs)
    new = pd.DataFrame([dict(model=m, site=s, **r) for (m, s, _, _, _), r in zip(jobs, res) if r is not None])
    out = out_dir(a.cohort) / "metrics.csv"
    if out.exists():
        old = pd.read_csv(out)
        new = pd.concat([old[~old.model.isin(a.models)], new], ignore_index=True)
    new.to_csv(out, index=False)
    print(f"wrote {out} ({len(new)} rows; scored {a.models})")


if __name__ == "__main__":
    main()
