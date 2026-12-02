#!/usr/bin/env python
"""Harmonized tables -> MEDS cohort using MIMIC-style codes.

Why MIMIC-style codes: the ETHOS `mimic` tokenization pipeline and the CEHR `MedsToBertMimic4`
conversion key on code prefixes (HOSPITAL_ADMISSION//, HOSPITAL_DISCHARGE//, ICU_ADMISSION//,
MEDS_BIRTH, MEDS_DEATH, GENDER//, LAB//, DIAGNOSIS//ICD//10//...).  Emitting the same prefixes lets
every MEDS-native pipeline (ETHOS, CEHR-BERT, CEHR-GPT, MEDS-Tab) run on MGB/MIMIC/eICU UNCHANGED.

Codes emitted per subject:
  GENDER//F|M (time null), MEDS_BIRTH (first ICU intime - age years), MEDS_DEATH (death_time)
  per hospital episode: HOSPITAL_ADMISSION//EW EMER. (insurance col = UNKNOWN),
                        HOSPITAL_DISCHARGE//<HOME|DIED>
  per ICU stay: ICU_ADMISSION//<unit_type>, ICU_DISCHARGE//<unit_type>  (icustay_id col = stay_id)
  labs:   LAB//<concept> with numeric_value
  vitals: LAB//<concept> with numeric_value, HOURLY-binned (median per subject/concept/hour)
  vent:   LAB//fio2_setting|peep|tidal_volume (hourly max), VENT//MECH_ON|MECH_OFF (hourly),
          VENT//MODE//<text> (hourly first)
  meds:   DRUG//<drug> (hourly dedup); vasopressor rate as LAB//vaso_rate//<drug> (hourly max)
  dx:     DIAGNOSIS//ICD//10//<code>  at the harmonized diagnosis time
Columns: subject_id, time, code, numeric_value (f32), text_value, insurance, icustay_id
(NO column named stay_id — ETHOS uses its presence to detect the ED extension).

Splits: metadata/subject_splits.parquet with train/test (5% test, seed 42) -> data/train/*.parquet
(N_TRAIN_SHARDS) and data/test/*.parquet (N_TEST_SHARDS), each shard sorted by subject_id, time.
Run: conda run -n medstab python tables_to_meds.py <site>
"""
from __future__ import annotations
import json, sys
from datetime import datetime
import numpy as np
import polars as pl
from common import BENCH_ROOT, site_dir, SEED, MEDS_TIME_SHIFT_DAYS

N_TRAIN_SHARDS, N_TEST_SHARDS, TEST_FRAC = 8, 2, 0.05


def hour_bin(lf: pl.LazyFrame) -> pl.LazyFrame:
    return lf.with_columns(time=pl.col("time").dt.truncate("1h"))


def main(site: str):
    hd = BENCH_ROOT / "harmonized" / site
    out = site_dir("meds", site)
    (out / "data" / "train").mkdir(parents=True, exist_ok=True); (out / "data" / "test").mkdir(parents=True, exist_ok=True)
    (out / "metadata").mkdir(exist_ok=True)
    pt = pl.read_parquet(hd / "patients.parquet"); icu = pl.read_parquet(hd / "icustays.parquet")
    first_in = icu.group_by("subject_id").agg(pl.col("intime").min().alias("first_intime"))
    pt = pt.join(first_in, on="subject_id", how="inner")
    parts = []
    # static + birth + death
    parts.append(pt.select("subject_id", time=pl.lit(None).cast(pl.Datetime("us")), code=pl.lit("GENDER//") + pl.col("sex").fill_null("UNKNOWN"), numeric_value=pl.lit(None).cast(pl.Float32)).lazy())
    parts.append(pt.select("subject_id", time=(pl.col("first_intime") - pl.duration(days=(pl.col("age").fill_null(60.0) * 365.25).cast(pl.Int64))).dt.truncate("1d"), code=pl.lit("MEDS_BIRTH"), numeric_value=pl.lit(None).cast(pl.Float32)).lazy())
    # BMI static event (ETHOS: BMIData.make_quantiles -> BMI + BMI//Q, and StaticDataCollector pivots
    # on the BMI prefix). Computed from the harmonized height/weight; subjects lacking either are
    # simply absent (the collector fills BMI//UNKNOWN for them).
    bmi = pt.filter(pl.col("weight_kg").is_not_null() & pl.col("height_cm").is_not_null()).with_columns(
        bmi=pl.col("weight_kg") / (pl.col("height_cm") / 100.0) ** 2)
    bmi = bmi.filter(pl.col("bmi").is_between(10, 100))
    parts.append(bmi.select("subject_id", time=pl.lit(None).cast(pl.Datetime("us")), code=pl.lit("BMI"),
                            numeric_value=pl.lit(None).cast(pl.Float32),
                            text_value=pl.col("bmi").round(1).cast(pl.String)).lazy())
    death = icu.filter(pl.col("death_time").is_not_null()).group_by("subject_id").agg(pl.col("death_time").min().alias("time"))
    parts.append(death.select("subject_id", "time", code=pl.lit("MEDS_DEATH"), numeric_value=pl.lit(None).cast(pl.Float32)).lazy())
    # hospital episodes
    ep = icu.group_by("subject_id", "hosp_admit_time").agg(pl.col("hosp_discharge_time").max(), pl.col("in_hospital_death").any())
    # race / marital_status columns on the admission rows: none of the three sites ships them, but
    # ETHOS's DemographicData.retrieve_demographics_from_hosp_adm reads these COLUMNS off the
    # HOSPITAL_ADMISSION rows to emit the RACE / MARITAL_STATUS events its StaticDataCollector then
    # pivots on (a missing pivot column is a hard error). UNKNOWN is a value MIMIC itself carries.
    parts.append(ep.select("subject_id", time=pl.col("hosp_admit_time"), code=pl.lit("HOSPITAL_ADMISSION//EW EMER."),
                           numeric_value=pl.lit(None).cast(pl.Float32),
                           race=pl.lit("UNKNOWN"), marital_status=pl.lit("UNKNOWN")).lazy())
    parts.append(ep.select("subject_id", time=pl.col("hosp_discharge_time"), code=pl.lit("HOSPITAL_DISCHARGE//") + pl.when(pl.col("in_hospital_death")).then(pl.lit("DIED")).otherwise(pl.lit("HOME")), numeric_value=pl.lit(None).cast(pl.Float32)).lazy())
    ut = pl.col("unit_type").fill_null("ICU").str.replace_all("/", "_")
    parts.append(icu.select("subject_id", time=pl.col("intime"), code=pl.lit("ICU_ADMISSION//") + ut, numeric_value=pl.lit(None).cast(pl.Float32), icustay_id=pl.col("stay_id")).lazy())
    parts.append(icu.select("subject_id", time=pl.col("outtime"), code=pl.lit("ICU_DISCHARGE//") + ut, numeric_value=pl.lit(None).cast(pl.Float32), icustay_id=pl.col("stay_id")).lazy())
    # labs
    parts.append(pl.scan_parquet(hd / "labs.parquet").select("subject_id", "time", code=pl.lit("LAB//") + pl.col("concept"), numeric_value=pl.col("value").cast(pl.Float32)))
    # vitals hourly median.  SBP/DBP charted in the same hour are emitted as ONE MIMIC-style
    # "Blood Pressure" text event ("120/80"): both the ETHOS mimic pipeline
    # (MeasurementData.process_blood_pressure -> VITAL//BLOOD_PRESSURE + VITAL//Q//SBP + VITAL//Q//DBP)
    # and CEHR's MedsToBertMimic4 (text->numeric rule) key on that code, and ETHOS's transform errors
    # out if the subset is empty. Unpaired sbp/dbp stay as plain LAB// events.
    v = hour_bin(pl.scan_parquet(hd / "vitals.parquet")).group_by("subject_id", "time", "concept").agg(pl.col("value").median())
    bp = (v.filter(pl.col("concept").is_in(["sbp", "dbp"])).collect(engine="streaming")
          .pivot(on="concept", index=["subject_id", "time"], values="value"))
    if "sbp" in bp.columns and "dbp" in bp.columns:
        paired = bp.filter(pl.col("sbp").is_not_null() & pl.col("dbp").is_not_null())
        parts.append(paired.select("subject_id", "time", code=pl.lit("Blood Pressure"), numeric_value=pl.lit(None).cast(pl.Float32),
                                   text_value=pl.col("sbp").round().cast(pl.Int64).cast(pl.String) + pl.lit("/") + pl.col("dbp").round().cast(pl.Int64).cast(pl.String)).lazy())
        unpaired = bp.filter(pl.col("sbp").is_null() | pl.col("dbp").is_null()).unpivot(index=["subject_id", "time"], variable_name="concept", value_name="value").drop_nulls("value")
        parts.append(unpaired.select("subject_id", "time", code=pl.lit("LAB//") + pl.col("concept"), numeric_value=pl.col("value").cast(pl.Float32)).lazy())
        v = v.filter(~pl.col("concept").is_in(["sbp", "dbp"]))
    parts.append(v.select("subject_id", "time", code=pl.lit("LAB//") + pl.col("concept"), numeric_value=pl.col("value").cast(pl.Float32)))
    # ventilation
    vt = hour_bin(pl.scan_parquet(hd / "ventilation.parquet"))
    num = vt.filter(pl.col("concept").is_in(["fio2_setting", "peep", "tidal_volume"])).group_by("subject_id", "time", "concept").agg(pl.col("value").max())
    parts.append(num.select("subject_id", "time", code=pl.lit("LAB//") + pl.col("concept"), numeric_value=pl.col("value").cast(pl.Float32)))
    mv = vt.filter(pl.col("concept") == "mech_vent_flag").group_by("subject_id", "time").agg(pl.col("value").max())
    parts.append(mv.select("subject_id", "time", code=pl.when(pl.col("value") >= 1).then(pl.lit("VENT//MECH_ON")).otherwise(pl.lit("VENT//MECH_OFF")), numeric_value=pl.lit(None).cast(pl.Float32)))
    md = vt.filter((pl.col("concept") == "vent_mode") & pl.col("text").is_not_null()).group_by("subject_id", "time").agg(pl.col("text").first())
    parts.append(md.select("subject_id", "time", code=pl.lit("VENT//MODE//") + pl.col("text").str.replace_all(r"[/ ]", "_"), numeric_value=pl.lit(None).cast(pl.Float32)))
    # meds
    m = hour_bin(pl.scan_parquet(hd / "medications.parquet"))
    parts.append(m.group_by("subject_id", "time", "drug").agg(pl.col("rate_mcg_kg_min").max()).select("subject_id", "time", code=pl.lit("DRUG//") + pl.col("drug").str.replace_all(r"[/ ]", "_"), numeric_value=pl.lit(None).cast(pl.Float32)))
    vr = m.filter(pl.col("rate_mcg_kg_min").is_not_null()).group_by("subject_id", "time", "drug").agg(pl.col("rate_mcg_kg_min").max())
    parts.append(vr.select("subject_id", "time", code=pl.lit("LAB//vaso_rate//") + pl.col("drug"), numeric_value=pl.col("rate_mcg_kg_min").cast(pl.Float32)))
    # diagnoses
    parts.append(pl.scan_parquet(hd / "diagnoses.parquet").select("subject_id", "time", code=pl.lit("DIAGNOSIS//ICD//10//") + pl.col("icd10"), numeric_value=pl.lit(None).cast(pl.Float32)))

    def norm(lf: pl.LazyFrame) -> pl.LazyFrame:
        names = lf.collect_schema().names()
        return lf.select(
            pl.col("subject_id").cast(pl.Int64), pl.col("time").cast(pl.Datetime("us")), pl.col("code").cast(pl.String),
            pl.col("numeric_value").cast(pl.Float32),
            (pl.col("text_value") if "text_value" in names else pl.lit(None)).cast(pl.String).alias("text_value"),
            pl.when(pl.col("code").str.starts_with("HOSPITAL_ADMISSION")).then(pl.lit("UNKNOWN")).otherwise(None).cast(pl.String).alias("insurance"),
            (pl.col("icustay_id") if "icustay_id" in names else pl.lit(None)).cast(pl.Int64).alias("icustay_id"),
            (pl.col("race") if "race" in names else pl.lit(None)).cast(pl.String).alias("race"),
            (pl.col("marital_status") if "marital_status" in names else pl.lit(None)).cast(pl.String).alias("marital_status"))
    ev = pl.concat([norm(p) for p in parts], how="vertical").filter(pl.col("code").is_not_null())
    # drop events before birth or after death+1d? keep simple: drop events with time < birth
    # Keep only subjects that have static data (GENDER + MEDS_BIRTH), i.e. the ICU cohort: a subject
    # with events but no ICU stay gets no statics, and ETHOS's InferenceDataset indexes
    # static_data[subject_id] unconditionally (KeyError mid-training otherwise).
    cohort = pt.select("subject_id").unique()
    ev = ev.join(cohort.lazy(), on="subject_id", how="semi")
    shift = MEDS_TIME_SHIFT_DAYS.get(site, 0)
    if shift:
        ev = ev.with_columns(time=pl.col("time") + pl.duration(days=shift))
        print(f"[{site}] shifted MEDS timestamps by +{shift} days (pre-1970 epoch guard)", flush=True)
    ev = ev.collect(engine="streaming")
    print(f"[{site}] events={ev.height:,} subjects={ev['subject_id'].n_unique():,}", flush=True)
    # splits
    subj = np.sort(ev["subject_id"].unique().to_numpy())
    rng = np.random.default_rng(SEED); perm = rng.permutation(subj)
    n_test = int(len(subj) * TEST_FRAC)
    split = pl.DataFrame({"subject_id": subj}).join(pl.DataFrame({"subject_id": perm[:n_test], "split": ["test"] * n_test}), on="subject_id", how="left").with_columns(pl.col("split").fill_null("train"))
    split.write_parquet(out / "metadata" / "subject_splits.parquet")
    shard = pl.DataFrame({"subject_id": subj, "shard": (np.arange(len(subj)) % N_TRAIN_SHARDS)})
    ev = ev.join(split, on="subject_id").join(shard, on="subject_id")
    ev = ev.with_columns(shard=pl.when(pl.col("split") == "test").then(pl.col("shard") % N_TEST_SHARDS).otherwise(pl.col("shard")))
    ev = ev.sort("subject_id", "time", nulls_last=False)
    for sp, ns in [("train", N_TRAIN_SHARDS), ("test", N_TEST_SHARDS)]:
        for i in range(ns):
            part = ev.filter((pl.col("split") == sp) & (pl.col("shard") == i)).drop("split", "shard")
            part.write_parquet(out / "data" / sp / f"{i}.parquet")
    codes = ev.group_by("code").len().sort("code").select("code", description=pl.col("code"), parent_codes=pl.lit([]).cast(pl.List(pl.String)))
    codes.write_parquet(out / "metadata" / "codes.parquet")
    json.dump({"dataset_name": f"{site.upper()}-harmonized", "dataset_version": "1.0", "etl_name": "mgb_bench.tables_to_meds", "etl_version": "1.0", "meds_version": "0.3.3", "created_at": datetime.now().isoformat()}, open(out / "metadata" / "dataset.json", "w"))
    print(ev.with_columns(p=pl.col("code").str.split("//").list.get(0)).group_by("p").len().sort("len", descending=True))
    print(f"[{site}] wrote MEDS to {out}; splits:", split.group_by("split").len().to_dicts())


if __name__ == "__main__":
    main(sys.argv[1])
