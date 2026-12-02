"""Which rows an analysis runs on: the sepsis-primary cohort, its sensitivity variants, or all ICU.

One place for the mapping from a cohort name to (row flag, sites, output directory), so every
re-scoring script selects rows and names files the same way.

    cohort           row flag (sepsis_rows.py)   sites              results directory
    sepsis           sepsis                      mgb, mimic, eicu   results/sepsis_primary/
    all_icu          every sampled grid row      mgb, mimic, eicu   results/all_icu_secondary/
    sepsis_seymour   sepsis_seymour              mgb, mimic         results/sepsis_sensitivity/sepsis_seymour/
    sepsis_48h       sepsis_48h                  mgb, mimic         results/sepsis_sensitivity/sepsis_48h/
    abx_any          abx_any                     mgb, mimic, eicu   results/sepsis_sensitivity/abx_any/

eICU-CRD joined the primary `sepsis` cohort on 2026-10-13 using proxy culture and antibiotic
sources (sepsis_cohort.py docstring); the two sensitivity variants built on the Seymour onset
remain MGB / MIMIC-IV only.  `abx_any` is a labelled sensitivity analysis and is not suspected
infection.  Models are never refitted per cohort:
the stored out-of-fold (MGB) and transferred (external) predictions are re-scored on the rows.
"""
from __future__ import annotations
from pathlib import Path
import polars as pl
from common import BENCH_ROOT

COHORTS = {
    "sepsis": ("sepsis", ("mgb", "mimic", "eicu"), "sepsis_primary"),
    "all_icu": (None, ("mgb", "mimic", "eicu"), "all_icu_secondary"),
    "sepsis_seymour": ("sepsis_seymour", ("mgb", "mimic"), "sepsis_sensitivity/sepsis_seymour"),
    "sepsis_48h": ("sepsis_48h", ("mgb", "mimic"), "sepsis_sensitivity/sepsis_48h"),
    "abx_any": ("abx_any", ("mgb", "mimic", "eicu"), "sepsis_sensitivity/abx_any"),
}


def sites(cohort: str) -> tuple[str, ...]:
    return COHORTS[cohort][1]


def out_dir(cohort: str) -> Path:
    p = BENCH_ROOT / "results" / COHORTS[cohort][2]
    p.mkdir(parents=True, exist_ok=True)
    return p


def row_flags(site: str, cohort: str) -> pl.DataFrame:
    """stay_id, k, keep (bool) for every sampled grid row of the site."""
    r = pl.read_parquet(BENCH_ROOT / "sepsis" / site / "rows.parquet")
    flag = COHORTS[cohort][0]
    return r.select("stay_id", "k", keep=pl.lit(True) if flag is None else pl.col(flag))
