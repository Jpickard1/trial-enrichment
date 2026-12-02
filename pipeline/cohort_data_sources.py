#!/usr/bin/env python
"""Cohort figures for the Data Sources paragraph, on the full grid of each site (run with BENCH_ROOT = the full-grid view).

Per site:
  grid patients / stays       subjects and stays with at least one grid point (the population every full-grid result uses)
  admission SOFA              total SOFA at each stay's first grid point (k = 0, the 24 h window ending at ICU admission + 0 h)
  dysfunction_any_<organ>     stays with the organ's sub-score >= 2 at any grid point (includes dysfunction present at admission)
  onset_<organ>               stays with new-onset dysfunction: a sub-score >= 2 after an earlier observed sub-score < 2
                              in the same stay (the event the models forecast)
  pao2_estimated_frac         grid points with no arterial PaO2 in the window (PaO2 then estimated from SpO2)
  fio2_default_frac           grid points with a respiratory sub-score but no charted FiO2 (21% assumed)
Out: BENCH_ROOT/results/cohort_data_sources.csv, one row per site.  Refuses to overwrite unless --force.
Run: BENCH_ROOT=/data/nguyenha/bfm/mgb_bench_v2_full python cohort_data_sources.py [--force]
"""
from __future__ import annotations
import argparse
import sys
import polars as pl
from common import BENCH_ROOT, ORGANS, SITES


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    out = BENCH_ROOT / "results" / "cohort_data_sources.csv"
    if out.exists() and not a.force:
        sys.exit(f"refusing to overwrite {out} (pass --force)")
    rows = []
    for s in SITES:
        d = pl.read_parquet(BENCH_ROOT / "labels" / s / "labels_wide.parquet",
                            columns=["subject_id", "stay_id", "k", "sofa_total"] + [f"sofa_{o}" for o in ORGANS]).sort("stay_id", "k")
        first = d.group_by("stay_id").first()
        n_st = d["stay_id"].n_unique()
        r = dict(site=s, grid_patients=d["subject_id"].n_unique(), grid_stays=n_st,
                 adm_sofa_median=first["sofa_total"].median(), adm_sofa_q1=first["sofa_total"].quantile(0.25),
                 adm_sofa_q3=first["sofa_total"].quantile(0.75))
        for o in ORGANS:
            c = f"sofa_{o}"
            x = d.select("stay_id", c).drop_nulls(c).with_columns(ok=(pl.col(c) < 2).cast(pl.Int8))
            x = x.with_columns(prior_ok=pl.col("ok").cum_max().shift(1).over("stay_id").fill_null(0))
            r[f"dysfunction_any_{o}"] = x.filter(pl.col(c) >= 2)["stay_id"].n_unique()
            r[f"onset_{o}"] = x.filter((pl.col(c) >= 2) & (pl.col("prior_ok") == 1))["stay_id"].n_unique()
        so = pl.read_parquet(BENCH_ROOT / "sofa" / s / "sofa6h.parquet", columns=["stay_id", "k", "pao2", "fio2_setting", "sofa_resp"])
        so = so.join(d.select("stay_id", "k"), on=["stay_id", "k"], how="semi")
        r["pao2_estimated_frac"] = so["pao2"].is_null().mean()
        r["fio2_default_frac"] = so.filter(pl.col("sofa_resp").is_not_null())["fio2_setting"].is_null().mean()
        rows.append(r)
        print(r, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
