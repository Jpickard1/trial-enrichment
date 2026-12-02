#!/usr/bin/env python
"""PRISM discrimination restricted to grid points with suspected infection (aux_flags.si).

Same predictions, labels and subject-level bootstrap as metrics.py; only the rows differ.  The
models are NOT refitted on the subgroup: this asks how the all-ICU model performs on the
population a sepsis trial would screen.
Out: results/subgroup_si_metrics.csv   (site, task, subset in {all, si}, n, n_subjects, n_pos, auroc/auprc + CI)
Run: conda run -n bench python subgroup_auroc.py [model]
"""
from __future__ import annotations
import os
import sys
import pandas as pd
import polars as pl
from joblib import Parallel, delayed
from common import BENCH_ROOT, SEED
from metrics import _one_task
from probe_eval import TASKS, load_grid


def main(model: str = "prism") -> None:
    jobs = []
    for site in ("mgb", "mimic"):          # eICU's microLab is too sparse to define the subgroup
        g = load_grid(site)
        aux = pl.read_parquet(BENCH_ROOT / "sofa" / site / "aux_flags.parquet").select("stay_id", "k", "si")
        pr = pl.read_parquet(BENCH_ROOT / "preds" / model / f"{site}.parquet").select([f"p_{t}" for t in TASKS])
        df = g.select(["subject_id", "stay_id", "k"] + [f"y_{t}" for t in TASKS]).hstack(pr).join(aux, on=["stay_id", "k"], how="left")
        for name, d in (("all", df), ("si", df.filter(pl.col("si")))):
            jobs += [(site, name, t, d.select("subject_id", f"y_{t}", f"p_{t}")) for t in TASKS]
    res = Parallel(n_jobs=int(os.environ.get("BENCH_METRICS_JOBS", "16")))(delayed(_one_task)(t, d, 1000, SEED) for _, _, t, d in jobs)
    rows = [dict(site=s, subset=n, **r) for (s, n, _, _), r in zip(jobs, res) if r is not None]
    out = BENCH_ROOT / "results" / "subgroup_si_metrics.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main(*sys.argv[1:])
