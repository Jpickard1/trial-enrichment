#!/usr/bin/env python
"""Apply the adult-only cohort cut to harmonized tables that were built before the converter had it.

convert_eicu.py now drops patients under MIN_AGE itself.  Re-running it means re-reading every raw
eICU-CRD table, so this script produces the same result from tables that already exist: the
converter keeps or drops whole subjects (every event table is joined to the kept stays), so
removing the under-age subjects from each table is equivalent to converting with the filter on.
subject_id values are assigned before the filter and do not change.

Reads  <src_root>/harmonized/<site>/*.parquet
Writes BENCH_ROOT/harmonized/<site>/*.parquet      (BENCH_ROOT must differ from <src_root>)
Run:   BENCH_ROOT=<new root> python filter_min_age.py eicu <src_root> [min_age]
"""
from __future__ import annotations
import sys
from pathlib import Path
import polars as pl
from common import BENCH_ROOT, site_dir


def main(site: str, src_root: str, min_age: float = 18.0) -> None:
    src = Path(src_root) / "harmonized" / site
    dst = site_dir("harmonized", site)
    assert src.resolve() != dst.resolve(), "refusing to filter the harmonized tables in place"
    pts = pl.read_parquet(src / "patients.parquet")
    keep = pts.filter(pl.col("age") >= min_age).select("subject_id")
    icu = pl.read_parquet(src / "icustays.parquet")
    print(f"[{site}] patients {pts.height:,} -> {keep.height:,} (removed {pts.height - keep.height:,} under {min_age:g}); "
          f"stays {icu.height:,} -> {icu.join(keep, on='subject_id', how='semi').height:,}", flush=True)
    for f in sorted(src.glob("*.parquet")):
        lf = pl.scan_parquet(f)
        if "subject_id" not in lf.collect_schema().names() or f.name == "subject_map.parquet":
            lf.sink_parquet(dst / f.name)          # id maps are copied whole
            continue
        n0 = lf.select(pl.len()).collect().item()
        lf.join(keep.lazy(), on="subject_id", how="semi").sink_parquet(dst / f.name)
        n1 = pl.scan_parquet(dst / f.name).select(pl.len()).collect().item()
        print(f"  {f.name:22s} {n0:>13,} -> {n1:>13,} rows (removed {n0 - n1:,})", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 18.0)
