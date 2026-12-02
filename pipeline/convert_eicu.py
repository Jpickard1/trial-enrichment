#!/usr/bin/env python
r"""eICU-CRD v2.0 -> canonical harmonized tables (schema.py).

Run (from this directory):
    /data/nguyenha/miniforge3/envs/medstab/bin/python convert_eicu.py
Output: BENCH_ROOT/harmonized/eicu/*.parquet  (+ subject_map.parquet)
Intermediates: BENCH_ROOT/tmp_eicu/ (raw csv.gz decompressed once, then polars scan_csv).

Synthetic time scheme (eICU only has minute offsets from ICU-unit admission)
---------------------------------------------------------------------------
* base(uniquepid) = 2000-01-01 + (crc32(uniquepid) % 365) days     (deterministic; spreads
  patients over a calendar year so they do not all share one date).
* A patient's hospital stays (patienthealthsystemstayid) are ordered by
  (min hospitaldischargeyear, patienthealthsystemstayid) and placed sequentially without overlap:
      hosp_admit_time[k] = base + sum_{j<k} (hosp_duration_j + 30 days)
  where hosp_duration_j = (max hospitaldischargeoffset - min hospitaladmitoffset) of that hospital stay.
* For every ICU stay in hospital stay k:
      intime           = hosp_admit_time[k] - hospitaladmitoffset minutes
                         (hospitaladmitoffset is <= 0 minutes from unit admit back to hospital admit,
                          so hosp_admit_time = intime + hospitaladmitoffset minutes, exactly)
      outtime          = intime + unitdischargeoffset minutes
      hosp_discharge   = intime + hospitaldischargeoffset minutes
      event time       = intime + <table>offset minutes
  ICU stays of the same hospital stay thus share one hospital admission timestamp and keep their
  true relative spacing.  Absolute dates are meaningless; only within-subject consistency matters.

Ids: subject_id = dense int64 over uniquepid (subject_map.parquet); stay_id = patientunitstayid.

Mapping decisions
* Cohort: adults only (age at the first kept ICU stay >= 18), matching convert_mimic.py.  Added
  2026-10-13; the harmonized tables built before that date hold 432 patients under 18, and
  filter_min_age.py applies the same subject-level cut to them without re-reading the raw files.
* patients: age '> 89' -> 90, non-numeric/empty age dropped; gender Female/Male -> F/M else null;
  weight = admissionweight (fallback dischargeweight), null outside (20,400); height = admissionheight,
  null outside (100,250); site_id = str(hospitalid). One row per subject (first ICU stay).
* icustays: stays with unitdischargeoffset <= 0 dropped. death_time = outtime if unitdischargestatus
  == 'Expired', else hosp_discharge_time if hospitaldischargestatus == 'Expired', else null.
* diagnoses: diagnosis.icd9code is a comma list mixing ICD-9 and ICD-10; tokens kept if they look like
  ICD-10 (^[A-Z]\d{2}(\.[A-Z0-9]{1,4})?$) and are NOT ICD-9 E-codes (E + 3 digits) or V-codes
  (ICD-9 V-codes collide with ICD-10 V chapter; ICD-10 V = transport accidents, negligible here).
  time = intime + diagnosisoffset; source = 'encounter'.  admissionDx (text only) skipped.
* labs: labname -> concept (LAB_NAME_TO_MEASURE from PRISM eicu_sofa_config + extras, see LAB_MAP).
  FiO2 from lab goes to ventilation.fio2_setting (percent; <=1 -> x100).  clip_ranges applied.
* vitals: vitalPeriodic downsampled to one median per (stay, concept, 15-min bin); vitalAperiodic
  non-invasive BP as-is; GCS from nurseCharting ('Glasgow coma score' rows); urine_output from
  intakeOutput (celllabel contains 'urine' and not 'urinary', cellpath under Output).
* ventilation: respiratoryCharting FiO2/'FIO2 (%)' -> fio2_setting; PEEP/'PEEP/CPAP' -> peep;
  'Tidal Volume (set)'/'Tidal Volume Observed (VT)' -> tidal_volume; 'Ventilator Type',
  'Mechanical Ventilator Mode', 'Ventilator Support Mode' -> vent_mode (text).
  mech_vent_flag = 1 at treatment 'mechanical ventilation' offsets; respiratoryCare
  (ventstartoffset, ventendoffset) intervals expanded hourly (value 1) + a 0 row at the end
  (if ventendoffset <= ventstartoffset: a single 1 row at ventstartoffset); stays with neither
  source get a 1 at every vent_mode charting time.
* medications: vasopressors from infusionDrug (VASOPRESSOR_KEYS), rate unit parsed from the
  trailing parentheses of drugname: mcg/kg/min as-is; mcg/min / wt; mg/min x1000 / wt;
  mcg/kg/hr / 60; mcg/hr / 60 / wt; mg/hr x1000 / 60 / wt; mg/kg/min x1000; vasopressin units/min
  as-is, units/hr / 60; ml/hr / empty / unknown -> null rate (row kept).  wt = stay admissionweight
  (fallback dischargeweight, then infusionDrug.patientweight, then 80 kg).  Antibiotics from
  medication.drugname substring match (ANTIBIOTICS, first match), time = drugstartoffset.
"""
from __future__ import annotations
import re
import sys
import zlib
from datetime import datetime
from pathlib import Path

import polars as pl

from common import EICU_RAW, BENCH_ROOT, site_dir
from schema import conform, clip_ranges, validate, LAB_CONCEPTS, VITAL_CONCEPTS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared_core"))
from eicu_sofa_config import (LAB_NAME_TO_MEASURE, VITALPERIODIC_COLS, VITALAPERIODIC_COLS,  # noqa: E402
                              VASOPRESSOR_KEYS, URINE_LABEL_MATCH, URINE_LABEL_EXCLUDE)

OUT = site_dir("harmonized", "eicu")
TMP = BENCH_ROOT / "tmp_eicu"
TMP.mkdir(parents=True, exist_ok=True)
BASE = datetime(2000, 1, 1)
MIN_AGE = 18   # adults only, as convert_mimic.py (anchor_age >= 18); the MGB delivery has no one under 18

# PRISM measure names -> schema concepts, plus extras
_PRISM2SCHEMA = {"platelets": "platelets", "creatinine": "creatinine", "bilirubin": "bilirubin_total",
                 "pao2": "pao2", "hemoglobin": "hemoglobin", "hematocrit": "hematocrit", "wbc": "wbc",
                 "albumin": "albumin", "sodium": "sodium", "potassium": "potassium", "glucose": "glucose"}
LAB_MAP = {k: _PRISM2SCHEMA[v] for k, v in LAB_NAME_TO_MEASURE.items() if v in _PRISM2SCHEMA}
LAB_MAP.update({"lactate": "lactate", "BUN": "bun", "bicarbonate": "bicarbonate", "HCO3": "bicarbonate",
                "PT - INR": "inr", "ALT (SGPT)": "alt", "AST (SGOT)": "ast", "paCO2": "pco2", "pH": "ph",
                "troponin - T": "troponin", "troponin - I": "troponin", "CRP": "crp"})
assert set(LAB_MAP.values()) <= set(LAB_CONCEPTS)

VP_COLS = {"heartrate": "heart_rate", "systemicsystolic": "sbp", "systemicdiastolic": "dbp",
           "systemicmean": "mbp", "sao2": "spo2", "respiration": "resp_rate", "temperature": "temp_c"}
VA_COLS = {"noninvasivesystolic": "sbp", "noninvasivediastolic": "dbp", "noninvasivemean": "mbp"}
assert set(VP_COLS) == set(VITALPERIODIC_COLS) and set(VA_COLS) == set(VITALAPERIODIC_COLS)
GCS_MAP = {"GCS Total": "gcs_total", "Eyes": "gcs_eye", "Verbal": "gcs_verbal", "Motor": "gcs_motor"}

RESP_MAP = {"FiO2": "fio2_setting", "FIO2 (%)": "fio2_setting", "PEEP": "peep", "PEEP/CPAP": "peep",
            "Tidal Volume (set)": "tidal_volume", "Tidal Volume Observed (VT)": "tidal_volume",
            "Ventilator Type": "vent_mode", "Mechanical Ventilator Mode": "vent_mode",
            "Ventilator Support Mode": "vent_mode"}

ANTIBIOTICS = [  # (canonical name, [substrings]) -- order matters (first match wins)
    ("vancomycin", ["vancomycin"]), ("metronidazole", ["metronidazole"]), ("cefepime", ["cefepime"]),
    ("piperacillin-tazobactam", ["piperacillin", "zosyn"]),
    ("trimethoprim-sulfamethoxazole", ["sulfamethoxazole", "bactrim"]), ("meropenem", ["meropenem"]),
    ("ceftriaxone", ["ceftriaxone"]), ("ciprofloxacin", ["ciprofloxacin"]),
    ("ampicillin-sulbactam", ["unasyn", "ampicillin-sulbactam"]), ("ampicillin", ["ampicillin"]),
    ("azithromycin", ["azithromycin"]), ("doxycycline", ["doxycycline"]), ("cefazolin", ["cefazolin"]),
    ("linezolid", ["linezolid"]), ("levofloxacin", ["levofloxacin"]), ("ceftazidime", ["ceftazidime"]),
    ("amoxicillin-clavulanate", ["clavulanate", "augmentin"]), ("oxacillin", ["oxacillin"]),
    ("clindamycin", ["clindamycin"]), ("imipenem-cilastatin", ["imipenem"]), ("amoxicillin", ["amoxicillin"]),
    ("daptomycin", ["daptomycin"]), ("penicillin", ["penicillin"]), ("ertapenem", ["ertapenem"]),
    ("ceftaroline", ["ceftaroline"]), ("gentamicin", ["gentamicin"]), ("tobramycin", ["tobramycin"]),
    ("aztreonam", ["aztreonam"]), ("moxifloxacin", ["moxifloxacin"]),
]


def raw(name: str) -> Path:
    """Decompressed csv under TMP (decompress once with pigz if missing)."""
    fp = TMP / f"{name}.csv"
    if not fp.exists() or fp.stat().st_size == 0:
        import subprocess
        with open(fp, "wb") as f:
            subprocess.run(["pigz", "-dc", str(EICU_RAW / f"{name}.csv.gz")], stdout=f, check=True)
    return fp


def scan(name: str, cols: list[str], dtypes: dict | None = None) -> pl.LazyFrame:
    return pl.scan_csv(raw(name), schema_overrides=dtypes or {}, infer_schema_length=100000).select(cols)


def with_time(lf: pl.LazyFrame, stays: pl.LazyFrame, offset_col: str) -> pl.LazyFrame:
    """Join stay anchors and build absolute event time from a minute offset."""
    return (lf.join(stays, on="patientunitstayid", how="inner")
            .with_columns(time=pl.col("intime") + pl.duration(minutes=pl.col(offset_col).cast(pl.Int64)))
            .drop(offset_col))


def main():
    # ------------------------------------------------------------------ patient / stays
    pt = pl.read_csv(raw("patient"), schema_overrides={"age": pl.String, "uniquepid": pl.String},
                     infer_schema_length=100000)
    sids = (pl.DataFrame({"uniquepid": sorted(pt["uniquepid"].unique().to_list())})
            .with_row_index("subject_id", offset=1).with_columns(pl.col("subject_id").cast(pl.Int64)))
    sids.write_parquet(OUT / "subject_map.parquet")
    pt = pt.join(sids, on="uniquepid")
    pt = pt.with_columns(base_days=pl.col("uniquepid").map_elements(
        lambda s: zlib.crc32(s.encode()) % 365, return_dtype=pl.Int64))
    # hospital stays: order & sequential placement
    hosp = (pt.group_by("uniquepid", "patienthealthsystemstayid")
            .agg(pl.col("hospitaldischargeyear").min().alias("yr"),
                 pl.col("hospitaladmitoffset").min().alias("adm_min"),
                 pl.col("hospitaldischargeoffset").max().alias("dc_max"))
            .with_columns(dur_min=(pl.col("dc_max") - pl.col("adm_min")).clip(lower_bound=0))
            .sort("uniquepid", "yr", "patienthealthsystemstayid")
            .with_columns(start_min=(pl.col("dur_min") + 30 * 1440).cum_sum().over("uniquepid") - pl.col("dur_min") - 30 * 1440)
            .select("patienthealthsystemstayid", "start_min"))
    pt = (pt.join(hosp, on="patienthealthsystemstayid")
          .with_columns(hosp_admit_time=pl.lit(BASE) + pl.duration(days=pl.col("base_days"), minutes=pl.col("start_min")))
          .with_columns(intime=pl.col("hosp_admit_time") - pl.duration(minutes=pl.col("hospitaladmitoffset").cast(pl.Int64))))
    pt = pt.with_columns(
        outtime=pl.col("intime") + pl.duration(minutes=pl.col("unitdischargeoffset").cast(pl.Int64)),
        hosp_discharge_time=pl.col("intime") + pl.duration(minutes=pl.col("hospitaldischargeoffset").cast(pl.Int64)),
        wt=pl.coalesce(pl.col("admissionweight"), pl.col("dischargeweight")).cast(pl.Float64),
        ht=pl.col("admissionheight").cast(pl.Float64),
        age_f=pl.when(pl.col("age") == "> 89").then(90.0).otherwise(pl.col("age").cast(pl.Float64, strict=False)),
        sex=pl.when(pl.col("gender") == "Female").then(pl.lit("F")).when(pl.col("gender") == "Male").then(pl.lit("M")).otherwise(None),
    ).with_columns(
        wt=pl.when((pl.col("wt") >= 20) & (pl.col("wt") <= 400)).then(pl.col("wt")).otherwise(None),
        ht=pl.when((pl.col("ht") >= 100) & (pl.col("ht") <= 250)).then(pl.col("ht")).otherwise(None),
    )
    pt = pt.filter(pl.col("unitdischargeoffset") > 0).sort("subject_id", "intime")
    print("stays kept:", pt.height, flush=True)

    patients = (pt.group_by("subject_id").agg(
        pl.col("age_f").first().alias("age"), pl.col("sex").drop_nulls().first(),
        pl.col("wt").drop_nulls().first().alias("weight_kg"), pl.col("ht").drop_nulls().first().alias("height_cm"),
        pl.col("hospitalid").first().cast(pl.String).alias("site_id"))
        .filter(pl.col("age").is_not_null() & (pl.col("age") >= MIN_AGE)).sort("subject_id"))
    conform(patients, "patients").write_parquet(OUT / "patients.parquet")
    keep_subj = patients.select("subject_id")
    pt = pt.join(keep_subj, on="subject_id")

    icu = pt.with_columns(
        stay_id=pl.col("patientunitstayid").cast(pl.Int64), unit_type=pl.col("unittype"),
        death_time=pl.when(pl.col("unitdischargestatus") == "Expired").then(pl.col("outtime"))
        .when(pl.col("hospitaldischargestatus") == "Expired").then(pl.col("hosp_discharge_time")).otherwise(None),
        in_hospital_death=(pl.col("unitdischargestatus") == "Expired") | (pl.col("hospitaldischargestatus") == "Expired"))
    conform(icu, "icustays").write_parquet(OUT / "icustays.parquet")
    stays = pt.select("patientunitstayid", "subject_id", pl.col("patientunitstayid").cast(pl.Int64).alias("stay_id"),
                      "intime", "wt").lazy()
    stays_noweight = stays.drop("wt")

    # ------------------------------------------------------------------ diagnoses
    dx = (scan("diagnosis", ["patientunitstayid", "diagnosisoffset", "icd9code"], {"icd9code": pl.String})
          .filter(pl.col("icd9code").is_not_null())
          .with_columns(tok=pl.col("icd9code").str.split(",")).explode("tok")
          .with_columns(tok=pl.col("tok").str.strip_chars().str.to_uppercase())
          .filter(pl.col("tok").str.contains(r"^[A-Z]\d{2}(\.[A-Z0-9]{1,4})?$") & ~pl.col("tok").str.contains(r"^(E\d{3}|V)"))
          .with_columns(icd10=pl.col("tok").str.replace_all(r"\.", ""), source=pl.lit("encounter")))
    dx = with_time(dx, stays_noweight, "diagnosisoffset").unique(["stay_id", "time", "icd10"])
    conform(dx, "diagnoses").sink_parquet(OUT / "diagnoses.parquet")
    print("diagnoses done", flush=True)

    # ------------------------------------------------------------------ labs (+ FiO2 for ventilation)
    lab = (scan("lab", ["patientunitstayid", "labresultoffset", "labname", "labresult"])
           .filter(pl.col("labname").is_in(list(LAB_MAP) + ["FiO2"]) & pl.col("labresult").is_not_null())
           .with_columns(value=pl.col("labresult").cast(pl.Float64, strict=False)))
    lab = with_time(lab, stays_noweight, "labresultoffset")
    lab_fio2 = lab.filter(pl.col("labname") == "FiO2").with_columns(concept=pl.lit("fio2_setting"))
    labs = (lab.filter(pl.col("labname") != "FiO2")
            .with_columns(concept=pl.col("labname").replace_strict(LAB_MAP, default=None)))
    conform(clip_ranges(labs), "labs").sink_parquet(OUT / "labs.parquet")
    print("labs done", flush=True)

    # ------------------------------------------------------------------ vitals
    vp = (scan("vitalPeriodic", ["patientunitstayid", "observationoffset"] + list(VP_COLS),
               {c: pl.Float64 for c in VP_COLS})
          .with_columns(bin=(pl.col("observationoffset").cast(pl.Int64) // 15))
          .group_by("patientunitstayid", "bin").agg([pl.col(c).median() for c in VP_COLS])
          .with_columns(observationoffset=pl.col("bin") * 15 + 7).drop("bin")
          .unpivot(index=["patientunitstayid", "observationoffset"], on=list(VP_COLS), variable_name="col", value_name="value")
          .filter(pl.col("value").is_not_null())
          .with_columns(concept=pl.col("col").replace_strict(VP_COLS)))
    vp = with_time(vp, stays_noweight, "observationoffset")
    conform(clip_ranges(vp), "vitals").sink_parquet(TMP / "vitals_periodic.parquet")
    print("vitalPeriodic done", flush=True)

    va = (scan("vitalAperiodic", ["patientunitstayid", "observationoffset"] + list(VA_COLS), {c: pl.Float64 for c in VA_COLS})
          .unpivot(index=["patientunitstayid", "observationoffset"], on=list(VA_COLS), variable_name="col", value_name="value")
          .filter(pl.col("value").is_not_null())
          .with_columns(concept=pl.col("col").replace_strict(VA_COLS)))
    va = with_time(va, stays_noweight, "observationoffset")

    gcs = (scan("nurseCharting", ["patientunitstayid", "nursingchartoffset", "nursingchartcelltypevallabel",
                                  "nursingchartcelltypevalname", "nursingchartvalue"], {"nursingchartvalue": pl.String})
           .filter((pl.col("nursingchartcelltypevallabel") == "Glasgow coma score") & pl.col("nursingchartcelltypevalname").is_in(list(GCS_MAP)))
           .with_columns(value=pl.col("nursingchartvalue").cast(pl.Float64, strict=False),
                         concept=pl.col("nursingchartcelltypevalname").replace_strict(GCS_MAP))
           .filter(pl.col("value").is_not_null()))
    gcs = with_time(gcs, stays_noweight, "nursingchartoffset")

    uo = (scan("intakeOutput", ["patientunitstayid", "intakeoutputoffset", "cellpath", "celllabel", "cellvaluenumeric"])
          .filter(pl.col("celllabel").str.to_lowercase().str.contains(URINE_LABEL_MATCH)
                  & ~pl.col("celllabel").str.to_lowercase().str.contains(URINE_LABEL_EXCLUDE)
                  & pl.col("cellpath").str.contains(r"\|Output")
                  & pl.col("cellvaluenumeric").is_not_null())
          .with_columns(value=pl.col("cellvaluenumeric").cast(pl.Float64, strict=False), concept=pl.lit("urine_output")))
    uo = with_time(uo, stays_noweight, "intakeoutputoffset")

    other = pl.concat([conform(clip_ranges(x), "vitals") for x in (va, gcs, uo)])
    other.sink_parquet(TMP / "vitals_other.parquet")
    pl.concat([pl.scan_parquet(TMP / "vitals_periodic.parquet"), pl.scan_parquet(TMP / "vitals_other.parquet")]) \
        .sink_parquet(OUT / "vitals.parquet")
    print("vitals done", flush=True)

    # ------------------------------------------------------------------ ventilation
    rc = (scan("respiratoryCharting", ["patientunitstayid", "respchartoffset", "respchartvaluelabel", "respchartvalue"],
               {"respchartvalue": pl.String})
          .filter(pl.col("respchartvaluelabel").is_in(list(RESP_MAP)))
          .with_columns(concept=pl.col("respchartvaluelabel").replace_strict(RESP_MAP),
                        num=pl.col("respchartvalue").str.strip_chars().str.replace("%", "").cast(pl.Float64, strict=False)))
    rc = with_time(rc, stays_noweight, "respchartoffset")
    rc_num = (pl.concat([rc.filter(pl.col("concept") != "vent_mode").select("subject_id", "stay_id", "time", "concept", "num"),
                         lab_fio2.select("subject_id", "stay_id", "time", "concept", pl.col("value").alias("num"))])
              .with_columns(value=pl.when((pl.col("concept") == "fio2_setting") & (pl.col("num") <= 1.0)).then(pl.col("num") * 100).otherwise(pl.col("num")),
                            text=pl.lit(None, dtype=pl.String)))
    rc_num = clip_ranges(rc_num)
    vmode = (rc.filter(pl.col("concept") == "vent_mode")
             .with_columns(value=pl.lit(None, dtype=pl.Float64), text=pl.col("respchartvalue").str.to_uppercase().str.strip_chars())
             .filter(pl.col("text").is_not_null() & (pl.col("text") != "")))
    # mech_vent_flag
    tr = (scan("treatment", ["patientunitstayid", "treatmentoffset", "treatmentstring"])
          .filter(pl.col("treatmentstring").str.to_lowercase().str.contains("mechanical ventilation"))
          .with_columns(value=pl.lit(1.0)))
    tr = with_time(tr, stays_noweight, "treatmentoffset").select("subject_id", "stay_id", "time", "value")
    care = (scan("respiratoryCare", ["patientunitstayid", "ventstartoffset", "ventendoffset"])
            .with_columns(pl.col("ventstartoffset").cast(pl.Int64), pl.col("ventendoffset").cast(pl.Int64))
            .filter(pl.col("ventstartoffset").is_not_null() & (pl.col("ventstartoffset") != 0) | (pl.col("ventendoffset") > 0)))
    care_iv = care.filter(pl.col("ventendoffset") > pl.col("ventstartoffset"))
    care_on = (care_iv.with_columns(off=pl.int_ranges(pl.col("ventstartoffset"), pl.col("ventendoffset"), 60))
               .explode("off").with_columns(value=pl.lit(1.0)))
    care_off = care_iv.with_columns(off=pl.col("ventendoffset"), value=pl.lit(0.0))
    care_single = (care.filter(~(pl.col("ventendoffset") > pl.col("ventstartoffset")))
                   .with_columns(off=pl.col("ventstartoffset"), value=pl.lit(1.0)))
    care_all = pl.concat([x.select("patientunitstayid", "off", "value") for x in (care_on, care_off, care_single)])
    care_all = with_time(care_all, stays_noweight, "off").select("subject_id", "stay_id", "time", "value")
    flags = pl.concat([tr, care_all]).collect()
    has_flag = flags.select("stay_id").unique()
    vmode_flag = (vmode.select("subject_id", "stay_id", "time", pl.lit(1.0).alias("value")).collect()
                  .join(has_flag, on="stay_id", how="anti"))
    flags = (pl.concat([flags, vmode_flag]).unique(["stay_id", "time", "value"])
             .with_columns(concept=pl.lit("mech_vent_flag"), text=pl.lit(None, dtype=pl.String)).lazy())
    vent = pl.concat([conform(x, "ventilation") for x in (rc_num, vmode, flags)])
    vent.sink_parquet(OUT / "ventilation.parquet")
    print("ventilation done", flush=True)

    # ------------------------------------------------------------------ medications
    inf = (scan("infusionDrug", ["patientunitstayid", "infusionoffset", "drugname", "drugrate", "patientweight"],
                {"drugrate": pl.String, "patientweight": pl.String})
           .with_columns(dn=pl.col("drugname").str.to_lowercase()))
    drug_expr = None
    for key, canon in VASOPRESSOR_KEYS.items():
        e = pl.when(pl.col("dn").str.contains(key, literal=True)).then(pl.lit(canon))
        drug_expr = e if drug_expr is None else drug_expr.when(pl.col("dn").str.contains(key, literal=True)).then(pl.lit(canon))
    inf = (inf.with_columns(drug=drug_expr.otherwise(None)).filter(pl.col("drug").is_not_null())
           .with_columns(unit=pl.col("dn").str.extract(r"\(([^()]*)\)\s*$", 1).str.strip_chars(),
                         rate_raw=pl.col("drugrate").str.strip_chars().cast(pl.Float64, strict=False),
                         pw=pl.col("patientweight").cast(pl.Float64, strict=False)))
    inf = with_time(inf, stays, "infusionoffset")
    inf = inf.with_columns(w=pl.coalesce(pl.col("wt"), pl.when((pl.col("pw") >= 20) & (pl.col("pw") <= 400)).then(pl.col("pw")), pl.lit(80.0)))
    u, r, w = pl.col("unit"), pl.col("rate_raw"), pl.col("w")
    rate = (pl.when(u == "mcg/kg/min").then(r).when(u == "mcg/min").then(r / w).when(u == "mg/min").then(r * 1000 / w)
            .when(u == "mcg/kg/hr").then(r / 60).when(u == "mcg/hr").then(r / 60 / w).when(u == "mg/hr").then(r * 1000 / 60 / w)
            .when(u == "mg/kg/min").then(r * 1000).otherwise(None))
    vp_rate = pl.when(u == "units/min").then(r).when(u == "units/hr").then(r / 60).otherwise(None)
    inf = inf.with_columns(rate_mcg_kg_min=pl.when(pl.col("drug") == "vasopressin").then(vp_rate).otherwise(rate), category=pl.lit("vasopressor"))
    inf = inf.with_columns(rate_mcg_kg_min=pl.when(pl.col("rate_mcg_kg_min") < 0).then(None).otherwise(pl.col("rate_mcg_kg_min")))

    med = (scan("medication", ["patientunitstayid", "drugstartoffset", "drugname"], {"drugname": pl.String})
           .filter(pl.col("drugname").is_not_null()).with_columns(dn=pl.col("drugname").str.to_lowercase()))
    ab_expr = None
    for canon, subs in ANTIBIOTICS:
        cond = pl.any_horizontal([pl.col("dn").str.contains(s, literal=True) for s in subs])
        ab_expr = pl.when(cond).then(pl.lit(canon)) if ab_expr is None else ab_expr.when(cond).then(pl.lit(canon))
    med = (med.with_columns(drug=ab_expr.otherwise(None)).filter(pl.col("drug").is_not_null())
           .with_columns(category=pl.lit("antibiotic"), rate_mcg_kg_min=pl.lit(None, dtype=pl.Float64)))
    med = with_time(med, stays_noweight, "drugstartoffset")
    pl.concat([conform(inf, "medications"), conform(med, "medications")]).sink_parquet(OUT / "medications.parquet")
    print("medications done", flush=True)

    # ------------------------------------------------------------------ validate + sanity
    counts = validate(OUT)
    print("ROW COUNTS", counts)
    icu_h = pl.read_parquet(OUT / "icustays.parquet")
    n_stays = icu_h.height
    print(f"subjects={pl.read_parquet(OUT / 'patients.parquet').height} stays={n_stays} "
          f"in_hosp_death={icu_h['in_hospital_death'].mean():.3f} "
          f"median_LOS_h={(icu_h['outtime'] - icu_h['intime']).dt.total_hours().median()}")

    def frac(tbl, cond):
        n = pl.scan_parquet(OUT / f"{tbl}.parquet").filter(cond).select(pl.col("stay_id").n_unique()).collect().item()
        return n / n_stays

    print(f"frac stays with heart_rate: {frac('vitals', pl.col('concept') == 'heart_rate'):.3f}")
    print(f"frac stays with creatinine: {frac('labs', pl.col('concept') == 'creatinine'):.3f}")
    print(f"frac stays with gcs_total:  {frac('vitals', pl.col('concept') == 'gcs_total'):.3f}")
    print(f"frac stays with mech_vent_flag==1: {frac('ventilation', (pl.col('concept') == 'mech_vent_flag') & (pl.col('value') == 1)):.3f}")
    print(f"frac stays with fio2_setting: {frac('ventilation', pl.col('concept') == 'fio2_setting'):.3f}")
    print(f"frac stays with urine_output: {frac('vitals', pl.col('concept') == 'urine_output'):.3f}")
    v = pl.read_parquet(OUT / "medications.parquet").filter(pl.col("category") == "vasopressor")
    print("vaso rows:", v.height, "rate non-null frac:", round(v["rate_mcg_kg_min"].is_not_null().mean(), 3))
    print(v.group_by("drug").agg(pl.len(), pl.col("rate_mcg_kg_min").median(), pl.col("rate_mcg_kg_min").is_not_null().mean().alias("rate_cov")).sort("len", descending=True))
    print("antibiotic rows:", pl.read_parquet(OUT / "medications.parquet").filter(pl.col("category") == "antibiotic").height)
    with pl.Config(tbl_rows=50):
        for t in ("vitals", "labs", "ventilation"):
            print(t, pl.scan_parquet(OUT / f"{t}.parquet").group_by("concept").agg(pl.len(), pl.col("value").median().alias("median"),
                  pl.col("value").quantile(0.05).alias("p05"), pl.col("value").quantile(0.95).alias("p95")).sort("concept").collect())
        print("vent_mode text:", pl.scan_parquet(OUT / "ventilation.parquet").filter(pl.col("concept") == "vent_mode").group_by("text").len().sort("len", descending=True).head(15).collect())
        print("diagnoses top:", pl.scan_parquet(OUT / "diagnoses.parquet").group_by("icd10").len().sort("len", descending=True).head(10).collect())
    print("DONE")


if __name__ == "__main__":
    main()
