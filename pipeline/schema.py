"""Canonical harmonized table schema shared by MGB / MIMIC-IV / eICU.

Every site converter (convert_<site>.py) must emit exactly these tables under
BENCH_ROOT/harmonized/<site>/.  Times are naive datetime[us] (site-local, date-shifted is fine;
only within-subject consistency matters).  Ids are int64.  All concept strings are the MGB
concept vocabulary (the MGB delivery already uses them) so downstream code is site-agnostic.

patients   : subject_id, age (years at first ICU admission, float), sex ('F'|'M'|null),
             weight_kg (float|null), height_cm (float|null), site_id (str; hospital / site label)
icustays   : subject_id, stay_id, unit_type (str|null), intime, outtime,
             hosp_admit_time (datetime|null), hosp_discharge_time (datetime|null),
             death_time (datetime|null), in_hospital_death (bool)
diagnoses  : subject_id, stay_id (null ok), time (datetime; problem-list -> first ICU intime,
             billing/encounter -> hospital discharge), icd10 (str, upper, WITHOUT dot),
             source ('problem_list'|'billing'|'encounter')
labs       : subject_id, stay_id (null ok), time, concept (LAB_CONCEPTS), value (float)
vitals     : subject_id, stay_id (null ok), time, concept (VITAL_CONCEPTS), value (float)
medications: subject_id, stay_id (null ok), time, drug (lower str), category
             ('vasopressor'|'antibiotic'|'other'), rate_mcg_kg_min (float|null; vasopressors only,
             vasopressin in units/min stored here as-is with drug=='vasopressin')
ventilation: subject_id, stay_id (null ok), time, concept (VENT_CONCEPTS), value (float|null),
             text (str|null)   # mech_vent_flag value 0/1; fio2_setting in PERCENT (21-100)
"""
from __future__ import annotations
import polars as pl

LAB_CONCEPTS = [
    "glucose", "hematocrit", "wbc", "platelets", "creatinine", "bilirubin_total", "lactate",
    "pao2", "inr", "hemoglobin", "bun", "bicarbonate", "sodium", "potassium", "alt", "ast",
    "albumin", "troponin", "crp", "procalcitonin", "pco2", "ph",
]
VITAL_CONCEPTS = [
    "heart_rate", "sbp", "dbp", "mbp", "spo2", "resp_rate", "temp_c",
    "gcs_total", "gcs_motor", "gcs_verbal", "gcs_eye", "urine_output",
]
VENT_CONCEPTS = ["mech_vent_flag", "fio2_setting", "peep", "tidal_volume", "vent_mode"]
VASOPRESSORS = ["norepinephrine", "epinephrine", "dopamine", "dobutamine", "vasopressin",
                "phenylephrine", "milrinone"]

# Physiologic sanity bounds (from the MGB delivery's load_prism_mgb.py, extended).
RANGES = {
    "heart_rate": (10, 300), "sbp": (20, 300), "dbp": (5, 225), "mbp": (10, 250),
    "spo2": (10, 100), "resp_rate": (0, 90), "temp_c": (25, 44),
    "gcs_total": (3, 15), "gcs_motor": (1, 6), "gcs_verbal": (1, 5), "gcs_eye": (1, 4),
    "urine_output": (0, 5000),
    "glucose": (5, 2000), "hematocrit": (5, 75), "wbc": (0, 300), "platelets": (0, 2000),
    "creatinine": (0, 30), "bilirubin_total": (0, 75), "lactate": (0, 40),
    "pao2": (10, 700), "inr": (0, 30), "hemoglobin": (1, 25), "bun": (0, 250),
    "bicarbonate": (2, 60), "sodium": (90, 200), "potassium": (1, 12),
    "alt": (0, 20000), "ast": (0, 20000), "albumin": (0, 7), "troponin": (0, 100000),
    "crp": (0, 1000), "procalcitonin": (0, 1000), "pco2": (5, 250), "ph": (6.5, 8.0),
    "fio2_setting": (21, 100), "peep": (0, 50), "tidal_volume": (0, 2000),
}

SCHEMAS = {
    "patients": {"subject_id": pl.Int64, "age": pl.Float64, "sex": pl.String,
                 "weight_kg": pl.Float64, "height_cm": pl.Float64, "site_id": pl.String},
    "icustays": {"subject_id": pl.Int64, "stay_id": pl.Int64, "unit_type": pl.String,
                 "intime": pl.Datetime("us"), "outtime": pl.Datetime("us"),
                 "hosp_admit_time": pl.Datetime("us"), "hosp_discharge_time": pl.Datetime("us"),
                 "death_time": pl.Datetime("us"), "in_hospital_death": pl.Boolean},
    "diagnoses": {"subject_id": pl.Int64, "stay_id": pl.Int64, "time": pl.Datetime("us"),
                  "icd10": pl.String, "source": pl.String},
    "labs": {"subject_id": pl.Int64, "stay_id": pl.Int64, "time": pl.Datetime("us"),
             "concept": pl.String, "value": pl.Float64},
    "vitals": {"subject_id": pl.Int64, "stay_id": pl.Int64, "time": pl.Datetime("us"),
               "concept": pl.String, "value": pl.Float64},
    "medications": {"subject_id": pl.Int64, "stay_id": pl.Int64, "time": pl.Datetime("us"),
                    "drug": pl.String, "category": pl.String, "rate_mcg_kg_min": pl.Float64},
    "ventilation": {"subject_id": pl.Int64, "stay_id": pl.Int64, "time": pl.Datetime("us"),
                    "concept": pl.String, "value": pl.Float64, "text": pl.String},
}


def conform(df: pl.DataFrame | pl.LazyFrame, table: str) -> pl.DataFrame | pl.LazyFrame:
    """Select + cast to the canonical schema (adds missing nullable cols as null)."""
    spec = SCHEMAS[table]
    cols = df.collect_schema().names() if isinstance(df, pl.LazyFrame) else df.columns
    exprs = []
    for c, t in spec.items():
        if c in cols:
            exprs.append(pl.col(c).cast(t, strict=False).alias(c))
        else:
            exprs.append(pl.lit(None).cast(t).alias(c))
    return df.select(exprs)


def clip_ranges(df: pl.LazyFrame, concept_col: str = "concept", value_col: str = "value") -> pl.LazyFrame:
    lo = pl.col(concept_col).replace_strict({k: float(v[0]) for k, v in RANGES.items()}, default=None, return_dtype=pl.Float64)
    hi = pl.col(concept_col).replace_strict({k: float(v[1]) for k, v in RANGES.items()}, default=None, return_dtype=pl.Float64)
    return df.filter(pl.col(value_col).is_not_null() & (lo.is_null() | ((pl.col(value_col) >= lo) & (pl.col(value_col) <= hi))))


def validate(site_dir) -> dict:
    """Light validation: every table present, schema conforms, key stats."""
    from pathlib import Path
    site_dir = Path(site_dir)
    out = {}
    for t, spec in SCHEMAS.items():
        fp = site_dir / f"{t}.parquet"
        assert fp.exists(), f"missing {fp}"
        lf = pl.scan_parquet(fp)
        sch = lf.collect_schema()
        for c, ty in spec.items():
            assert c in sch.names(), f"{t}: missing column {c}"
            assert sch[c] == ty, f"{t}.{c}: {sch[c]} != {ty}"
        n = lf.select(pl.len()).collect().item()
        out[t] = n
    return out
