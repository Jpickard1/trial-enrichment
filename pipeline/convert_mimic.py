#!/usr/bin/env python
"""Raw MIMIC-IV v3.1 (hosp/ + icu/ csv.gz) -> canonical harmonized tables (schema.py).

Run (from this directory):
  nohup /data/nguyenha/miniforge3/envs/medstab/bin/python convert_mimic.py > $BENCH_ROOT/convert_mimic.log 2>&1
Output: BENCH_ROOT/harmonized/mimic/*.parquet
Temp:   BENCH_ROOT/tmp_mimic/  (one-time pigz decompression of chartevents/labevents + itemid-filtered parquets;
        re-used on re-runs, delete to rebuild)

Decisions (mirror convert_mgb.py where applicable)
* Cohort: every adult (anchor_age >= 18) subject with >= 1 ICU stay with valid intime < outtime.
  subject_id / stay_id = MIMIC ids (already int64).
* age = anchor_age + (year(first ICU intime) - anchor_year).  sex = gender.  site_id = "BIDMC".
  weight_kg = earliest chartevents 226512 (Admission Weight kg) / 224639 (Daily Weight); height_cm = 226730.
  Both sanity-bounded like the MGB converter (20-400 kg, 100-250 cm).
* hosp_admit/discharge from admissions (hadm_id).  death_time = admissions.deathtime, else patients.dod
  (a date; treated as 00:00) if dod <= dischtime + 1 day.  in_hospital_death = death_time <= dischtime + 1 day.
* diagnoses: ICD-10 rows only (no ICD-9 crosswalk), time = dischtime, source = "billing", stay_id null.
* labs: stay_id = the subject's ICU stay whose [intime, outtime] contains charttime (else null).
* vitals: chartevents (stay_id from the row); temp F -> C; gcs_total = eye+verbal+motor when all three are charted at
  the same (stay_id, charttime); urine_output from outputevents (GU irrigant items 227488/227489 skipped).
* ventilation: fio2 223835 (<=1 -> x100), peep 220339, tidal_volume 224685 (observed), vent_mode 223849 (text, upper).
  mech_vent_flag: procedureevents 225792 intervals -> hourly 1 rows from starttime while < endtime, plus a 0 row at
  endtime; supplemented with a 1 row at every vent_mode charting whose mode is not null / 'Standby'.
* vasopressors: inputevents intervals expanded hourly (starttime + k h while < endtime); rate -> mcg/kg/min using the
  row's patientweight (fallback 80 kg).  Vasopressin stored in units/min.
* antibiotics: prescriptions.drug substring-matched (first match, ordered list) -> canonical name at starttime.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import subprocess
import polars as pl
from common import MIMIC_RAW, BENCH_ROOT, site_dir
from schema import conform, clip_ranges, validate, VASOPRESSORS, LAB_CONCEPTS, VITAL_CONCEPTS

OUT = site_dir("harmonized", "mimic")
TMP = BENCH_ROOT / "tmp_mimic"; TMP.mkdir(parents=True, exist_ok=True)
HOSP, ICU = MIMIC_RAW / "hosp", MIMIC_RAW / "icu"
SITE_ID = "BIDMC"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


# ------------------------------------------------------------------ item maps
LAB_ITEMS = {50912: "creatinine", 50885: "bilirubin_total", 51265: "platelets", 51301: "wbc", 51221: "hematocrit",
             51222: "hemoglobin", 51006: "bun", 50882: "bicarbonate", 50983: "sodium", 50971: "potassium",
             50931: "glucose", 50813: "lactate", 50821: "pao2", 50818: "pco2", 50820: "ph", 51237: "inr",
             50861: "alt", 50878: "ast", 50862: "albumin", 51003: "troponin", 50889: "crp"}
VITAL_ITEMS = {220045: "heart_rate", 220179: "sbp", 220050: "sbp", 220180: "dbp", 220051: "dbp", 220181: "mbp",
               220052: "mbp", 220277: "spo2", 220210: "resp_rate", 223762: "temp_c", 223761: "temp_f",
               220739: "gcs_eye", 223900: "gcs_verbal", 223901: "gcs_motor"}
VENT_ITEMS = {223835: "fio2_setting", 220339: "peep", 224685: "tidal_volume", 223849: "vent_mode"}
ANTHRO_ITEMS = {226512: "weight_adm", 224639: "weight_daily", 226730: "height_cm"}
CHART_ITEMS = sorted(set(VITAL_ITEMS) | set(VENT_ITEMS) | set(ANTHRO_ITEMS))
URINE_ITEMS = [226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558]  # 227488/227489 skipped
VASO_ITEMS = {221906: "norepinephrine", 221289: "epinephrine", 221662: "dopamine", 221653: "dobutamine",
              222315: "vasopressin", 221749: "phenylephrine", 221986: "milrinone"}
ABX = [  # (canonical, [substrings]) -- order matters (first match wins)
    ("vancomycin", ["vancomycin"]), ("metronidazole", ["metronidazole"]), ("cefepime", ["cefepime"]),
    ("piperacillin-tazobactam", ["piperacillin", "zosyn"]),
    ("trimethoprim-sulfamethoxazole", ["sulfamethoxazole", "bactrim"]),
    ("meropenem", ["meropenem"]), ("ceftriaxone", ["ceftriaxone"]), ("ciprofloxacin", ["ciprofloxacin"]),
    ("ampicillin-sulbactam", ["unasyn", "ampicillin-sulbactam"]), ("ampicillin", ["ampicillin"]),
    ("azithromycin", ["azithromycin"]), ("doxycycline", ["doxycycline"]), ("cefazolin", ["cefazolin"]),
    ("linezolid", ["linezolid"]), ("levofloxacin", ["levofloxacin"]), ("ceftazidime", ["ceftazidime"]),
    ("amoxicillin-clavulanate", ["clavulanate", "augmentin"]), ("oxacillin", ["oxacillin"]),
    ("clindamycin", ["clindamycin"]), ("imipenem-cilastatin", ["imipenem"]), ("amoxicillin", ["amoxicillin"]),
    ("daptomycin", ["daptomycin"]), ("penicillin", ["penicillin"]), ("ertapenem", ["ertapenem"]),
    ("ceftaroline", ["ceftaroline"]), ("gentamicin", ["gentamicin"]), ("tobramycin", ["tobramycin"]),
    ("aztreonam", ["aztreonam"]), ("moxifloxacin", ["moxifloxacin"]),
]

DT = pl.Datetime("us")


def _gz(name: str, cols: list[str] | None = None, dtypes: dict | None = None) -> pl.DataFrame:
    """Read a small/medium csv.gz fully (polars handles gzip; single-threaded decompression)."""
    return pl.read_csv(MIMIC_RAW / name, columns=cols, schema_overrides=dtypes, infer_schema_length=100_000)


def _ts(c: str) -> pl.Expr:
    return pl.col(c).str.strip_chars().str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False, time_unit="us")


def _decompress(gz: Path, csv: Path):
    if csv.exists():
        return
    part = csv.with_suffix(".csv.part")
    log(f"pigz -dc {gz.name} -> {csv}")
    with open(part, "wb") as f:
        subprocess.run(["pigz", "-dc", "-p", "16", str(gz)], stdout=f, check=True)
    part.rename(csv)


def _filtered(name: str, gz: Path, csv: Path, itemids: list[int], cols: list[str], schema: dict) -> pl.LazyFrame:
    """One-time: decompress big table, stream-filter by itemid to parquet (polars streaming engine)."""
    pq = TMP / f"{name}_filtered.parquet"
    if not pq.exists():
        _decompress(gz, csv)
        log(f"filter {name} by {len(itemids)} itemids -> {pq}")
        (pl.scan_csv(csv, schema_overrides=schema, infer_schema_length=0 if False else 10_000, low_memory=False)
         .select(cols).filter(pl.col("itemid").is_in(itemids))
         .sink_parquet(pq.with_suffix(".part.parquet")))
        pq.with_suffix(".part.parquet").rename(pq)
        log(f"  rows: {pl.scan_parquet(pq).select(pl.len()).collect().item():,}")
    return pl.scan_parquet(pq)


def main():
    # ------------------------------------------------------------------ base tables
    pts = _gz("hosp/patients.csv.gz")
    adm = _gz("hosp/admissions.csv.gz", ["subject_id", "hadm_id", "admittime", "dischtime", "deathtime"])
    icu = _gz("icu/icustays.csv.gz")
    pts = pts.with_columns(dod=pl.col("dod").cast(pl.String).str.strptime(DT, "%Y-%m-%d", strict=False))
    adm = adm.with_columns(admittime=_ts("admittime"), dischtime=_ts("dischtime"), deathtime=_ts("deathtime"))
    icu = icu.with_columns(intime=_ts("intime"), outtime=_ts("outtime"))
    icu = icu.filter(pl.col("intime").is_not_null() & pl.col("outtime").is_not_null() & (pl.col("outtime") > pl.col("intime")))
    icu = icu.join(pts.select("subject_id", "anchor_age"), on="subject_id").filter(pl.col("anchor_age") >= 18).drop("anchor_age")
    log(f"icustays (valid, adult): {icu.height:,} stays, {icu['subject_id'].n_unique():,} subjects")
    stay_ids = icu["stay_id"].implode()
    subj_ids = icu["subject_id"].unique().implode()
    first_in = icu.group_by("subject_id").agg(pl.col("intime").min().alias("first_intime"))

    # ------------------------------------------------------------------ chartevents (filtered, cached)
    ce_schema = {"subject_id": pl.Int64, "hadm_id": pl.Int64, "stay_id": pl.Int64, "caregiver_id": pl.Int64,
                 "charttime": pl.String, "storetime": pl.String, "itemid": pl.Int64, "value": pl.String,
                 "valuenum": pl.Float64, "valueuom": pl.String, "warning": pl.Int64}
    ce = _filtered("chartevents", ICU / "chartevents.csv.gz", TMP / "chartevents.csv", CHART_ITEMS,
                   ["subject_id", "stay_id", "charttime", "itemid", "value", "valuenum"], ce_schema)
    ce = ce.with_columns(time=_ts("charttime")).filter(pl.col("time").is_not_null() & pl.col("stay_id").is_in(stay_ids))
    ce_pq = TMP / "chartevents_cohort.parquet"
    if not ce_pq.exists():
        ce.sink_parquet(ce_pq)
    ce = pl.scan_parquet(ce_pq)

    # ------------------------------------------------------------------ patients
    anthro = (ce.filter(pl.col("itemid").is_in(list(ANTHRO_ITEMS)) & pl.col("valuenum").is_not_null())
              .with_columns(kind=pl.col("itemid").replace_strict(ANTHRO_ITEMS, return_dtype=pl.String)).collect())
    wt = (anthro.filter(pl.col("kind").str.starts_with("weight") & (pl.col("valuenum") > 20) & (pl.col("valuenum") < 400))
          .sort("time").group_by("subject_id").agg(pl.col("valuenum").first().alias("weight_kg")))
    ht = (anthro.filter((pl.col("kind") == "height_cm") & (pl.col("valuenum") > 100) & (pl.col("valuenum") < 250))
          .sort("time").group_by("subject_id").agg(pl.col("valuenum").first().alias("height_cm")))
    patients = (pts.filter(pl.col("subject_id").is_in(subj_ids)).join(first_in, on="subject_id")
                .join(wt, on="subject_id", how="left").join(ht, on="subject_id", how="left")
                .with_columns(age=(pl.col("anchor_age") + (pl.col("first_intime").dt.year() - pl.col("anchor_year"))).cast(pl.Float64),
                              sex=pl.when(pl.col("gender").is_in(["F", "M"])).then(pl.col("gender")).otherwise(None),
                              site_id=pl.lit(SITE_ID)))
    conform(patients, "patients").write_parquet(OUT / "patients.parquet")
    log("patients written", patients.height)

    # ------------------------------------------------------------------ icustays
    icu_h = (icu.join(adm, on=["subject_id", "hadm_id"], how="left").join(pts.select("subject_id", "dod"), on="subject_id", how="left")
             .with_columns(death_time=pl.when(pl.col("deathtime").is_not_null()).then(pl.col("deathtime"))
                           .when(pl.col("dod").is_not_null() & pl.col("dischtime").is_not_null() & (pl.col("dod") <= pl.col("dischtime") + pl.duration(days=1))).then(pl.col("dod"))
                           .otherwise(None))
             .with_columns(in_hospital_death=pl.col("death_time").is_not_null() & (pl.col("death_time") <= pl.col("dischtime") + pl.duration(days=1)),
                           unit_type=pl.col("first_careunit"), hosp_admit_time=pl.col("admittime"), hosp_discharge_time=pl.col("dischtime"))
             .with_columns(in_hospital_death=pl.col("in_hospital_death").fill_null(False)))
    conform(icu_h, "icustays").write_parquet(OUT / "icustays.parquet")
    icu_h = pl.read_parquet(OUT / "icustays.parquet")
    log("icustays written", icu_h.height, "in_hospital_death rate", round(icu_h["in_hospital_death"].mean(), 4))
    stays_for_join = icu_h.select("subject_id", "stay_id", "intime", "outtime")

    def attach_stay(lf: pl.LazyFrame) -> pl.LazyFrame:
        """stay_id = ICU stay whose [intime, outtime] contains time (first by intime), else null."""
        lf = lf.with_row_index("_i")
        m = (lf.select("_i", "subject_id", "time").join(stays_for_join.lazy(), on="subject_id", how="inner")
             .filter((pl.col("time") >= pl.col("intime")) & (pl.col("time") <= pl.col("outtime")))
             .sort("_i", "intime").unique("_i", keep="first").select("_i", "stay_id"))
        return lf.join(m, on="_i", how="left").drop("_i")

    # ------------------------------------------------------------------ diagnoses
    dx = (_gz("hosp/diagnoses_icd.csv.gz", dtypes={"icd_code": pl.String})
          .filter((pl.col("icd_version") == 10) & pl.col("subject_id").is_in(subj_ids))
          .join(adm.select("hadm_id", "dischtime"), on="hadm_id", how="left")
          .with_columns(icd10=pl.col("icd_code").str.to_uppercase().str.replace_all(r"\.", "").str.strip_chars(),
                        time=pl.col("dischtime"), source=pl.lit("billing"))
          .filter(pl.col("time").is_not_null() & (pl.col("icd10").str.len_chars() >= 3)))
    conform(dx, "diagnoses").write_parquet(OUT / "diagnoses.parquet")
    log("diagnoses written", dx.height)

    # ------------------------------------------------------------------ labs
    le_schema = {"labevent_id": pl.Int64, "subject_id": pl.Int64, "hadm_id": pl.Int64, "specimen_id": pl.Int64,
                 "itemid": pl.Int64, "order_provider_id": pl.String, "charttime": pl.String, "storetime": pl.String,
                 "value": pl.String, "valuenum": pl.Float64, "valueuom": pl.String, "ref_range_lower": pl.Float64,
                 "ref_range_upper": pl.Float64, "flag": pl.String, "priority": pl.String, "comments": pl.String}
    le = _filtered("labevents", HOSP / "labevents.csv.gz", TMP / "labevents.csv", sorted(LAB_ITEMS),
                   ["subject_id", "charttime", "itemid", "valuenum", "valueuom"], le_schema)
    labs = (le.filter(pl.col("subject_id").is_in(subj_ids) & pl.col("valuenum").is_not_null())
            .with_columns(time=_ts("charttime"), concept=pl.col("itemid").replace_strict(LAB_ITEMS, return_dtype=pl.String),
                          value=pl.col("valuenum"))
            .filter(pl.col("time").is_not_null()).collect())
    labs = attach_stay(labs.lazy())
    labs = clip_ranges(labs)
    conform(labs, "labs").collect().write_parquet(OUT / "labs.parquet")
    log("labs written", pl.scan_parquet(OUT / "labs.parquet").select(pl.len()).collect().item())

    # ------------------------------------------------------------------ vitals
    vit = (ce.filter(pl.col("itemid").is_in(list(VITAL_ITEMS)) & pl.col("valuenum").is_not_null())
           .with_columns(concept=pl.col("itemid").replace_strict(VITAL_ITEMS, return_dtype=pl.String))
           .with_columns(value=pl.when(pl.col("concept") == "temp_f").then((pl.col("valuenum") - 32.0) * 5.0 / 9.0).otherwise(pl.col("valuenum")),
                         concept=pl.when(pl.col("concept") == "temp_f").then(pl.lit("temp_c")).otherwise(pl.col("concept")))
           .select("subject_id", "stay_id", "time", "concept", "value").collect())
    gcs = (vit.filter(pl.col("concept").is_in(["gcs_eye", "gcs_verbal", "gcs_motor"]))
           .group_by("subject_id", "stay_id", "time", "concept").agg(pl.col("value").first())
           .pivot(on="concept", index=["subject_id", "stay_id", "time"], values="value"))
    for c in ["gcs_eye", "gcs_verbal", "gcs_motor"]:
        if c not in gcs.columns:
            gcs = gcs.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
    gcs = (gcs.filter(pl.col("gcs_eye").is_not_null() & pl.col("gcs_verbal").is_not_null() & pl.col("gcs_motor").is_not_null())
           .select("subject_id", "stay_id", "time", concept=pl.lit("gcs_total"), value=pl.col("gcs_eye") + pl.col("gcs_verbal") + pl.col("gcs_motor")))
    uo = (_gz("icu/outputevents.csv.gz", ["subject_id", "stay_id", "charttime", "itemid", "value"], {"value": pl.Float64})
          .filter(pl.col("itemid").is_in(URINE_ITEMS) & pl.col("stay_id").is_in(stay_ids) & pl.col("value").is_not_null())
          .with_columns(time=_ts("charttime"), concept=pl.lit("urine_output")).filter(pl.col("time").is_not_null())
          .select("subject_id", "stay_id", "time", "concept", "value"))
    vitals = pl.concat([vit, gcs, uo]).lazy()
    vitals = clip_ranges(vitals)
    conform(vitals, "vitals").collect().write_parquet(OUT / "vitals.parquet")
    del vit, gcs, uo
    log("vitals written", pl.scan_parquet(OUT / "vitals.parquet").select(pl.len()).collect().item())

    # ------------------------------------------------------------------ ventilation
    vent = (ce.filter(pl.col("itemid").is_in(list(VENT_ITEMS)))
            .with_columns(concept=pl.col("itemid").replace_strict(VENT_ITEMS, return_dtype=pl.String))
            .with_columns(value=pl.when(pl.col("concept") == "vent_mode").then(None)
                          .when((pl.col("concept") == "fio2_setting") & (pl.col("valuenum") <= 1.0)).then(pl.col("valuenum") * 100)
                          .otherwise(pl.col("valuenum")),
                          text=pl.when(pl.col("concept") == "vent_mode").then(pl.col("value").str.to_uppercase().str.strip_chars()).otherwise(None))
            .filter(((pl.col("concept") == "vent_mode") & pl.col("text").is_not_null() & (pl.col("text") != "")) | pl.col("value").is_not_null())
            .select("subject_id", "stay_id", "time", "concept", "value", "text").collect())
    # clip_ranges drops null values -> keep the text-only vent_mode rows aside and clip only numeric concepts
    vent = pl.concat([clip_ranges(vent.filter(pl.col("concept") != "vent_mode").lazy()).collect(),
                      vent.filter(pl.col("concept") == "vent_mode")])
    # mech_vent_flag from invasive-ventilation procedure intervals, hourly 1s + a 0 at endtime
    pe = (_gz("icu/procedureevents.csv.gz", ["subject_id", "stay_id", "starttime", "endtime", "itemid"])
          .filter((pl.col("itemid") == 225792) & pl.col("stay_id").is_in(stay_ids))
          .with_columns(st=_ts("starttime"), en=_ts("endtime")).filter(pl.col("st").is_not_null() & pl.col("en").is_not_null() & (pl.col("en") > pl.col("st"))))
    pe = pe.with_columns(n=((pl.col("en") - pl.col("st")).dt.total_seconds() / 3600.0).ceil().cast(pl.Int64).clip(1, None))
    mv1 = (pe.with_columns(k=pl.int_ranges(0, pl.col("n"))).explode("k")
           .select("subject_id", "stay_id", time=pl.col("st") + pl.duration(hours=pl.col("k")), concept=pl.lit("mech_vent_flag"), value=pl.lit(1.0), text=pl.lit(None, dtype=pl.String)))
    mv0 = pe.select("subject_id", "stay_id", time=pl.col("en"), concept=pl.lit("mech_vent_flag"), value=pl.lit(0.0), text=pl.lit(None, dtype=pl.String))
    mv_mode = (vent.filter((pl.col("concept") == "vent_mode") & ~pl.col("text").is_in(["STANDBY", "NULL"]))
               .select("subject_id", "stay_id", "time", concept=pl.lit("mech_vent_flag"), value=pl.lit(1.0), text=pl.lit(None, dtype=pl.String)))
    mv = pl.concat([mv1, mv0, mv_mode]).unique(["stay_id", "time", "value"])
    # if a 1 and a 0 coincide at the same timestamp keep the 1 (an ongoing/next interval)
    mv = mv.sort("stay_id", "time", "value", descending=[False, False, True]).unique(["stay_id", "time"], keep="first")
    vent = pl.concat([vent, mv])
    conform(vent, "ventilation").write_parquet(OUT / "ventilation.parquet")
    log("ventilation written", vent.height, "mech_vent intervals", pe.height)
    del vent, mv, mv1, mv0, mv_mode

    # ------------------------------------------------------------------ medications
    iv = (_gz("icu/inputevents.csv.gz", ["subject_id", "stay_id", "starttime", "endtime", "itemid", "rate", "rateuom", "patientweight"],
              {"rate": pl.Float64, "patientweight": pl.Float64})
          .filter(pl.col("itemid").is_in(list(VASO_ITEMS)) & pl.col("stay_id").is_in(stay_ids))
          .with_columns(st=_ts("starttime"), en=_ts("endtime"), drug=pl.col("itemid").replace_strict(VASO_ITEMS, return_dtype=pl.String),
                        w=pl.when((pl.col("patientweight") > 20) & (pl.col("patientweight") < 400)).then(pl.col("patientweight")).otherwise(80.0),
                        u=pl.col("rateuom").str.to_lowercase().str.strip_chars())
          .filter(pl.col("st").is_not_null()))
    iv = iv.with_columns(en=pl.when(pl.col("en").is_null() | (pl.col("en") <= pl.col("st"))).then(pl.col("st")).otherwise(pl.col("en")))
    rate = (pl.when(pl.col("u") == "mcg/kg/min").then(pl.col("rate"))
            .when(pl.col("u") == "mcg/min").then(pl.col("rate") / pl.col("w"))
            .when(pl.col("u") == "mg/kg/min").then(pl.col("rate") * 1000.0)
            .when(pl.col("u") == "mg/min").then(pl.col("rate") * 1000.0 / pl.col("w"))
            .when(pl.col("u") == "mcg/kg/hour").then(pl.col("rate") / 60.0)
            .when(pl.col("u") == "mg/hour").then(pl.col("rate") * 1000.0 / 60.0 / pl.col("w"))
            .when(pl.col("u") == "mg/kg/hour").then(pl.col("rate") * 1000.0 / 60.0)
            .otherwise(None))
    vp_rate = (pl.when(pl.col("u") == "units/min").then(pl.col("rate"))
               .when(pl.col("u") == "units/hour").then(pl.col("rate") / 60.0)
               .otherwise(None))
    iv = iv.with_columns(rate_mcg_kg_min=pl.when(pl.col("drug") == "vasopressin").then(vp_rate).otherwise(rate))
    iv = iv.with_columns(rate_mcg_kg_min=pl.when(pl.col("rate_mcg_kg_min") < 0).then(None).otherwise(pl.col("rate_mcg_kg_min")))
    log("vasopressor rateuom distribution:", iv.group_by("drug", "u").len().sort("drug", "len", descending=[False, True]).to_dicts())
    # expand hourly: times st + k h for k in [0, ceil(hours)) -- always includes the starttime row
    iv = iv.with_columns(n=((pl.col("en") - pl.col("st")).dt.total_seconds() / 3600.0).ceil().cast(pl.Int64).clip(1, None))
    vaso = (iv.with_columns(k=pl.int_ranges(0, pl.col("n"))).explode("k")
            .select("subject_id", "stay_id", time=pl.col("st") + pl.duration(hours=pl.col("k")), drug=pl.col("drug"),
                    category=pl.lit("vasopressor"), rate_mcg_kg_min=pl.col("rate_mcg_kg_min")))
    # antibiotics from prescriptions
    rx = (_gz("hosp/prescriptions.csv.gz", ["subject_id", "starttime", "drug"], {"drug": pl.String, "starttime": pl.String})
          .filter(pl.col("subject_id").is_in(subj_ids) & pl.col("drug").is_not_null())
          .with_columns(time=_ts("starttime"), d=pl.col("drug").str.to_lowercase()).filter(pl.col("time").is_not_null()))
    expr = pl.lit(None, dtype=pl.String)
    for canon, subs in reversed(ABX):
        cond = pl.any_horizontal([pl.col("d").str.contains(s, literal=True) for s in subs])
        expr = pl.when(cond).then(pl.lit(canon)).otherwise(expr)
    abx = (rx.with_columns(drug=expr).filter(pl.col("drug").is_not_null())
           .select("subject_id", "time", "drug", category=pl.lit("antibiotic"), rate_mcg_kg_min=pl.lit(None, dtype=pl.Float64)))
    abx = attach_stay(abx.lazy()).collect().select("subject_id", "stay_id", "time", "drug", "category", "rate_mcg_kg_min")
    med = pl.concat([vaso, abx])
    conform(med, "medications").write_parquet(OUT / "medications.parquet")
    log("medications written", med.height, "vaso", vaso.height, "abx", abx.height)

    # ------------------------------------------------------------------ validate + sanity stats
    counts = validate(OUT)
    log("VALIDATE OK; row counts:", counts)
    n_subj, n_stay = icu_h["subject_id"].n_unique(), icu_h.height
    print(f"subjects={n_subj:,} stays={n_stay:,}")
    vitals = pl.scan_parquet(OUT / "vitals.parquet"); labs = pl.scan_parquet(OUT / "labs.parquet"); vent = pl.scan_parquet(OUT / "ventilation.parquet")
    meds = pl.scan_parquet(OUT / "medications.parquet")

    def frac_stays(lf, cond):
        s = lf.filter(cond).select("stay_id").unique().collect()["stay_id"].drop_nulls()
        return s.is_in(icu_h["stay_id"].implode()).sum() / n_stay

    print(f"frac stays with >=1 heart_rate : {frac_stays(vitals, pl.col('concept') == 'heart_rate'):.4f}")
    print(f"frac stays with >=1 creatinine : {frac_stays(labs, pl.col('concept') == 'creatinine'):.4f}")
    print(f"frac stays with >=1 gcs_total  : {frac_stays(vitals, pl.col('concept') == 'gcs_total'):.4f}")
    print(f"frac stays with >=1 mech_vent=1: {frac_stays(vent, (pl.col('concept') == 'mech_vent_flag') & (pl.col('value') == 1)):.4f}")
    v = meds.filter(pl.col("category") == "vasopressor").collect()
    print(f"vasopressor rows with non-null rate: {v['rate_mcg_kg_min'].is_not_null().mean():.4f}")
    print(v.group_by("drug").agg(pl.len(), pl.col("rate_mcg_kg_min").median().alias("median_rate"), pl.col("rate_mcg_kg_min").is_not_null().mean().alias("rate_cov")).sort("drug"))
    print(meds.filter(pl.col("category") == "antibiotic").group_by("drug").len().sort("len", descending=True).collect())
    print("patients:", pl.read_parquet(OUT / "patients.parquet").select(pl.col("age").median(), pl.col("weight_kg").median(), pl.col("weight_kg").is_not_null().mean().alias("wt_cov"),
                                                                         pl.col("height_cm").median(), pl.col("height_cm").is_not_null().mean().alias("ht_cov"), (pl.col("sex") == "F").mean().alias("frac_F")))
    with pl.Config(tbl_rows=60):
        print("vitals per-concept:", vitals.group_by("concept").agg(pl.len(), pl.col("value").median().alias("median"), pl.col("value").quantile(0.05).alias("p05"), pl.col("value").quantile(0.95).alias("p95"), pl.col("stay_id").is_null().mean().alias("null_stay")).sort("concept").collect())
        print("labs per-concept:", labs.group_by("concept").agg(pl.len(), pl.col("value").median().alias("median"), pl.col("value").quantile(0.05).alias("p05"), pl.col("value").quantile(0.95).alias("p95"), pl.col("stay_id").is_null().mean().alias("null_stay")).sort("concept").collect())
        print("vent per-concept:", vent.group_by("concept").agg(pl.len(), pl.col("value").median().alias("median"), pl.col("value").quantile(0.05).alias("p05"), pl.col("value").quantile(0.95).alias("p95")).sort("concept").collect())
        print("vent modes top:", vent.filter(pl.col("concept") == "vent_mode").group_by("text").len().sort("len", descending=True).head(15).collect())
    log("DONE ->", OUT)


if __name__ == "__main__":
    main()
