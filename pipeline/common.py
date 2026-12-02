"""Shared paths and constants for the pipeline.

Every path below can be overridden through the environment variable of the same name.

Layout on the big local disk (BENCH_ROOT):
  harmonized/<site>/*.parquet     canonical tables (see schema.py)        site in {mgb, mimic, eicu}
  sofa/<site>/sofa6h.parquet      6h-grid SOFA subscores per ICU stay
  labels/<site>/labels.parquet    organ-failure labels on the 6h grid (long: one row per grid point x organ x horizon)
  grid/<site>/grid.parquet        the sampled prediction grid shared by EVERY model (subject_id, stay_id, prediction_time, fold)
  meds/<site>/{data,metadata}     MEDS cohort (MIMIC-style codes) consumed by ETHOS / CEHR / MEDS-Tab
  embeddings/<model>/<site>.npz   frozen embeddings aligned to grid rows
  preds/<model>/<site>.parquet    per-row predicted scores (one column per task)
  results/                        metrics tables + figures
"""
from __future__ import annotations
import os
from pathlib import Path

BENCH_ROOT = Path(os.environ.get("BENCH_ROOT", "/data/nguyenha/bfm/mgb_bench_v2"))
SITES = ["mgb", "mimic", "eicu"]

MGB_TABLES = Path(os.environ.get("MGB_TABLES", "/data/nguyenha/bfm/mgb_data/mgb_prism_DATA_2026_07_15_111237/tables"))
MIMIC_RAW = Path(os.environ.get("MIMIC_RAW", "/home/nguyenha/prism/data/mimic-iv/physionet.org/files/mimiciv/3.1"))
EICU_RAW = Path(os.environ.get("EICU_RAW", "/home/nguyenha/prism/data/eicu/physionet.org/files/eicu-crd/2.0"))

ORGANS = ["resp", "coag", "liver", "cardio", "cns", "renal"]
# Extended from [6, 24] to the full 6h..72h grid (2026-10-03).  The 6h and 24h label columns are
# unchanged by the extension; see make_labels.py's censoring note for why the default rule was kept.
HORIZONS_H = [6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72]
GRID_STEP_H = 6
DYSFUNCTION_THRESHOLD = 2          # organ failure onset: subscore < 2 -> >= 2 (PRISM definition)
N_FOLDS = 5                         # GroupKFold by subject_id (PRISM convention)
SEED = 42

# --- Epoch shift for the MEDS / token streams -------------------------------------------------
# MGB's de-identified timestamps sit in 1915-1926.  ETHOS's tensorizer drops every event with a
# pre-1970 timestamp (`filter(time >= 0)` on epoch microseconds), which silently empties the whole
# cohort, and other MEDS consumers assume a modern epoch too.  De-identified calendar dates carry no
# meaning -- only within-subject intervals do -- so the MEDS/token views shift MGB forward by a
# constant 100 years (36,525 days).  Every timestamp of a subject moves together, so intervals,
# ages and the ICU grid are unchanged.  The harmonized tables, SOFA grid and labels keep the
# original dates; anything mapping a grid `prediction_time` into the MEDS/token space must add
# MEDS_TIME_SHIFT_DAYS[site] (see embed_ethos.py / embed_cehr.py).
MEDS_TIME_SHIFT_DAYS = {"mgb": 36525, "mimic": 0, "eicu": 0}


def site_dir(kind: str, site: str) -> Path:
    p = BENCH_ROOT / kind / site
    p.mkdir(parents=True, exist_ok=True)
    return p
