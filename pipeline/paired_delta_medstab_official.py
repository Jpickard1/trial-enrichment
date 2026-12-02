#!/usr/bin/env python
"""Paired dAUROC of PRISM against the corrected MEDS-Tab run, merged into the benchmark family.

paired_delta_auroc_framec.csv holds prism vs 'medstab', the August fit on the hour-binned stream cut
at t_k (up to 59 min of look-ahead).  This script scores prism vs 'medstab_official'
(pipeline_medstab_official, cut at the last completed clock hour) with the same replicates, swaps it
in for the old row, and recomputes the Benjamini-Hochberg q-values of the benchmark family.  Every
other row is copied unchanged.  The old file is left as it is.

Out: BENCH_ROOT/results/paired_delta_auroc_framec_v2.csv           (all ICU, three sites)
     <cohort dir>/paired_delta_auroc_medstab_official.csv            with --cohort (that pair only)
Run: BENCH_HORIZONS=6,24 conda run -n bench python paired_delta_medstab_official.py [--cohort sepsis]
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import cohort as cohort_mod
from common import BENCH_ROOT, SITES
from paired_delta_auroc_framec import one_pair, bh
from probe_eval import TASKS

OLD, NEW = "medstab", "medstab_official"


def main() -> None:
    assert all(t.endswith(("_6h", "_24h")) for t in TASKS), "run with BENCH_HORIZONS=6,24"
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default=None); a = ap.parse_args()
    sites = cohort_mod.sites(a.cohort) if a.cohort else SITES
    rows = [r for rs in Parallel(n_jobs=len(sites), backend="loky")(
        delayed(one_pair)("benchmark", s, "prism", NEW, a.cohort) for s in sites) for r in rs]
    new = pd.DataFrame(rows)
    if a.cohort:
        out = cohort_mod.out_dir(a.cohort) / "paired_delta_auroc_medstab_official.csv"
        new.to_csv(out, index=False, float_format="%.6f"); print(f"wrote {out} ({len(new)} rows)"); return
    res = BENCH_ROOT / "results"
    old = pd.read_csv(res / "paired_delta_auroc_framec.csv")
    keep = old[~((old.family == "benchmark") & (old.model_b == OLD))]
    assert len(old) - len(keep) == len(new), (len(old), len(keep), len(new))
    df = pd.concat([keep, new], ignore_index=True)
    cell = (df.family == "benchmark") & (df.organ != "mean")
    for _, idx in df[cell].groupby("site").groups.items():
        df.loc[idx, "q_bh"] = bh(df.loc[idx, "p_two_sided"].to_numpy())
    untouched = df[df.family != "benchmark"].reset_index(drop=True)
    assert untouched.equals(old[old.family != "benchmark"].reset_index(drop=True))
    out = res / "paired_delta_auroc_framec_v2.csv"
    df.to_csv(out, index=False, float_format="%.6f"); print(f"wrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
