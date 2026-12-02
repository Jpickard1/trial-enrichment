#!/usr/bin/env python
"""Vocabulary-restricted MEDS view of an external site, for ETHOS embedding extraction.

ETHOS tensorizes with `code.replace_strict(vocab.stoi)` and NO default, so any code absent from the
(MGB) training vocabulary aborts tokenization.  Its `apply_vocab` transforms only cover a few
prefixes (LAB//, RACE, MARITAL_STATUS, TRANSFER_TO, DRG, HCPCS), so site-specific categorical codes
-- ICU unit types, ventilator modes, ICD codes MGB never saw -- slip through.  An MGB-trained model
cannot consume those tokens anyway, so for the external sites we keep only codes that occur in the
MGB MEDS cohort.  Numeric LAB// events are kept (their quantile tokens come from the MGB vocab).

Writes BENCH_ROOT/meds_ethos/<site>/all_view/*.parquet  (+ metadata symlinks)
Run: conda run -n medstab python make_ethos_ext_view.py <site>
"""
from __future__ import annotations
import shutil, sys
from pathlib import Path
import polars as pl
from common import BENCH_ROOT


# ICU unit names differ per site; MGB's categories are the vocabulary the model was trained on.
# Without this remap the filter below would drop EVERY ICU_ADMISSION / ICU_DISCHARGE row, and
# ETHOS's ICUStayData.process raises on an empty subset.
UNIT_MAP = {
    # MIMIC-IV first_careunit
    "Medical Intensive Care Unit (MICU)": "MICU",
    "Medical/Surgical Intensive Care Unit (MICU/SICU)": "MICU",
    "Surgical Intensive Care Unit (SICU)": "SICU",
    "Trauma SICU (TSICU)": "SICU",
    "Neuro Surgical Intensive Care Unit (Neuro SICU)": "NEURO_ICU",
    "Neuro Intermediate": "NEURO_ICU", "Neuro Stepdown": "NEURO_ICU",
    "Coronary Care Unit (CCU)": "CCU",
    "Cardiac Vascular Intensive Care Unit (CVICU)": "CARD_SICU",
    # eICU unittype
    "MICU": "MICU", "SICU": "SICU", "Med-Surg ICU": "GENERIC_ICU", "Neuro ICU": "NEURO_ICU",
    "Cardiac ICU": "CCU", "CCU-CTICU": "CCU", "CTICU": "CARD_SICU", "CSICU": "CSS_ICU",
}


def remap_units(df: pl.DataFrame, mgb_codes: set[str]) -> pl.DataFrame:
    """Rewrite ICU_ADMISSION//<unit> / ICU_DISCHARGE//<unit> onto the MGB unit vocabulary."""
    pref = pl.col("code").str.split("//").list.get(0)
    unit = pl.col("code").str.splitn("//", 2).struct[1]
    mapped = unit.replace_strict(UNIT_MAP, default="GENERIC_ICU", return_dtype=pl.String)
    is_icu = pl.col("code").str.starts_with("ICU_ADMISSION//") | pl.col("code").str.starts_with("ICU_DISCHARGE//")
    return df.with_columns(code=pl.when(is_icu).then(pref + pl.lit("//") + mapped).otherwise(pl.col("code")))


def main(site: str):
    mgb_codes = set(pl.read_parquet(BENCH_ROOT / "meds" / "mgb" / "metadata" / "codes.parquet")["code"].to_list())
    src = BENCH_ROOT / "meds" / site
    dst = BENCH_ROOT / "meds_ethos" / site / "all_view"
    dst.mkdir(parents=True, exist_ok=True)
    meta = BENCH_ROOT / "meds_ethos" / site / "metadata"
    meta.mkdir(parents=True, exist_ok=True)
    for f in (src / "metadata").glob("*"):
        tgt = meta / f.name
        if not tgt.exists():
            shutil.copy(f, tgt)
    kept = dropped = 0
    for f in sorted((src / "all_view").glob("*.parquet")):
        d = pl.read_parquet(f)
        n0 = d.height
        d = remap_units(d, mgb_codes)
        d = d.filter(pl.col("code").is_in(list(mgb_codes)))
        kept += d.height; dropped += n0 - d.height
        d.write_parquet(dst / f.name)
    print(f"[{site}] ethos view: kept {kept:,} rows, dropped {dropped:,} "
          f"({dropped / max(1, kept + dropped):.2%}) not in the MGB vocabulary -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1])
