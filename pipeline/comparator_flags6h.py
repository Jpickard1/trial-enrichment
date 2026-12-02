#!/usr/bin/env python
"""SOFA / qSOFA / SIRS screening flags on the Frame C benchmark grid.

The existing native-frame comparators (enrollment_analysis.comparator_flags) bin events with
`floor((t - intime) / 6h)`, so bin b spans [t_b, t_b + 6h): forward of the prediction instant.
That is consistent inside PRISM's native frame, where icu_day names an interval, but on the
benchmark grid t_k is an INSTANT and a flag built that way reads the whole 6h window the label is
computed from.  This module rebuilds the comparators with sofa6h.py's own `_binned` / `_window`
helpers, so every flag at t_k aggregates exactly (t_k - 24h, t_k], the same lookback the SOFA
sub-scores use and the same lookback PRISM's features use.

Criteria (all evaluated on the 24h window ending at t_k):
  SOFA  >= 2   total SOFA at t_k, read straight from labels_wide.parquet
  qSOFA >= 2   resp_rate >= 22, sbp <= 100, gcs_total < 15
  SIRS  >= 2   temp_c < 36 or > 38, heart_rate > 90, resp_rate > 20, wbc < 4 or > 12

Out: BENCH_ROOT/sofa/<site>/comparators6h.parquet  (stay_id, k, qsofa, sirs + the raw aggregates)
Run: conda run -n bench python comparator_flags6h.py <site>
"""
from __future__ import annotations
import sys
import polars as pl
from common import BENCH_ROOT, site_dir
from sofa6h import _grid, _binned, _window


def main(site: str) -> None:
    hd = BENCH_ROOT / "harmonized" / site
    icu = pl.read_parquet(hd / "icustays.parquet").filter(pl.col("outtime") > pl.col("intime"))
    grid = _grid(icu)
    vit = pl.scan_parquet(hd / "vitals.parquet")
    labs = pl.scan_parquet(hd / "labs.parquet")

    def agg(src, concept: str, how: str, name: str):
        f = {"min": pl.col("value").min(), "max": pl.col("value").max()}[how]
        return _binned(src.filter(pl.col("concept") == concept).select("subject_id", "time", "value"),
                       icu, "value", [f.alias(name)])

    # Both tails of temperature matter for SIRS, so it needs a min and a max.
    specs = [
        ("rr_max", agg(vit, "resp_rate", "max", "rr_max"), "max"),
        ("sbp_min", agg(vit, "sbp", "min", "sbp_min"), "min"),
        ("gcs_min", agg(vit, "gcs_total", "min", "gcs_min"), "min"),
        ("hr_max", agg(vit, "heart_rate", "max", "hr_max"), "max"),
        ("temp_min", agg(vit, "temp_c", "min", "temp_min"), "min"),
        ("temp_max", agg(vit, "temp_c", "max", "temp_max"), "max"),
        ("wbc_min", agg(labs, "wbc", "min", "wbc_min"), "min"),
        ("wbc_max", agg(labs, "wbc", "max", "wbc_max"), "max"),
    ]
    out = grid.clone()
    for name, a, how in specs:
        out = out.join(_window(a, grid, name, how), on=["stay_id", "k"], how="left")
        print(f"  [{site}] {name}: coverage={out[name].is_not_null().mean():.3f}", flush=True)

    # A missing component counts as not meeting that criterion, which is how a bedside screen
    # behaves: an unmeasured white count does not raise a SIRS point.
    q = (
        (pl.col("rr_max") >= 22).fill_null(False).cast(pl.Int8)
        + (pl.col("sbp_min") <= 100).fill_null(False).cast(pl.Int8)
        + (pl.col("gcs_min") < 15).fill_null(False).cast(pl.Int8)
    )
    s = (
        ((pl.col("temp_min") < 36) | (pl.col("temp_max") > 38)).fill_null(False).cast(pl.Int8)
        + (pl.col("hr_max") > 90).fill_null(False).cast(pl.Int8)
        + (pl.col("rr_max") > 20).fill_null(False).cast(pl.Int8)
        + ((pl.col("wbc_min") < 4) | (pl.col("wbc_max") > 12)).fill_null(False).cast(pl.Int8)
    )
    out = out.with_columns(qsofa=q, sirs=s)
    dst = site_dir("sofa", site) / "comparators6h.parquet"
    out.select(["stay_id", "k", "qsofa", "sirs"] + [n for n, _, _ in specs]).write_parquet(dst)
    print(f"[{site}] wrote {dst} rows={out.height} "
          f"qsofa>=2 {float((out['qsofa'] >= 2).mean()):.3f}  sirs>=2 {float((out['sirs'] >= 2).mean()):.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
