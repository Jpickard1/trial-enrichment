#!/usr/bin/env python
"""MGB delivery tables -> canonical harmonized tables (schema.py). Reference converter.

Run:  conda run -n medstab python convert_mgb.py
Output: BENCH_ROOT/harmonized/mgb/*.parquet  (+ subject_map.parquet, stay_map.parquet)

Decisions
* subject_id / stay_id: dense int64 re-index of trajectory_id / stay_id (maps saved).
* sex_code 1 -> F, 2 -> M, else null.  weight_raw is OUNCES -> kg.
* No hospital-admission table in the delivery: hosp_admit_time = ICU intime of the first stay
  of each "episode" (stays whose gaps are < 2 days are one episode), hosp_discharge_time =
  outcomes.hospital_discharge_time for the last episode, else episode's last outtime.
* in_hospital_death = death_time <= hosp_discharge_time + 1 day, the rule of convert_mimic.py.
  Until 2026-10-26 it was "died, and this is the subject's last episode", which also flagged
  deaths long after discharge (20,283 of 32,682 flagged stays).  outcomes.death_time is per
  subject, so a death time recorded before an episode (95 stays) still flags that episode.
* diagnoses have no timestamp: problem_list -> first ICU intime - 1 min (history known at
  admission); billing / encounter -> hospital discharge time (as in MIMIC MEDS).
* vasopressor rate: dose_unit mcg/kg/min used as-is; mcg/min / weight; mL/hr x concentration
  (parsed from dose_raw JSON 'strength', e.g. '4,000 mcg/mL' or '8 mg/250 mL') / 60 / weight.
  Vasopressin: units/min stored directly (units/hr / 60). Missing weight -> 80 kg.
* fio2_setting already in percent (0-100); values < 1 treated as fraction * 100.
"""
from __future__ import annotations
import json, re
import polars as pl
from common import MGB_TABLES, site_dir
from schema import conform, clip_ranges, VASOPRESSORS, LAB_CONCEPTS, VITAL_CONCEPTS

OUT = site_dir("harmonized", "mgb")
OZ_TO_KG = 0.0283495


def _read(name, cols=None):
    return pl.read_parquet(MGB_TABLES / f"{name}.parquet", columns=cols)


def main():
    pt = _read("patients"); icu = _read("icustays"); oc = _read("outcomes")
    # ---- id maps
    sids = pl.DataFrame({"trajectory_id": sorted(set(pt["trajectory_id"]) | set(icu["trajectory_id"]))})
    sids = sids.with_row_index("subject_id", offset=1).with_columns(pl.col("subject_id").cast(pl.Int64))
    sids.write_parquet(OUT / "subject_map.parquet")
    icu = icu.join(sids, on="trajectory_id").sort("subject_id", "intime")
    icu = icu.with_row_index("stay_id_int", offset=1).with_columns(pl.col("stay_id_int").cast(pl.Int64))
    icu.select("stay_id", "stay_id_int").write_parquet(OUT / "stay_map.parquet")
    smap = icu.select(pl.col("stay_id").alias("stay_id_str"), "stay_id_int")

    # ---- patients
    first_in = icu.group_by("subject_id").agg(pl.col("intime").min().alias("first_intime"))
    patients = (pt.join(sids, on="trajectory_id")
                .with_columns(
                    age=pl.col("age").cast(pl.Float64),
                    sex=pl.when(pl.col("sex_code") == "1").then(pl.lit("F")).when(pl.col("sex_code") == "2").then(pl.lit("M")).otherwise(None),
                    weight_kg=pl.when(pl.col("weight_raw") > 0).then(pl.col("weight_raw") * OZ_TO_KG).otherwise(None),
                    site_id=pl.col("hosp_modal"))
                .with_columns(weight_kg=pl.when((pl.col("weight_kg") > 20) & (pl.col("weight_kg") < 400)).then(pl.col("weight_kg")).otherwise(None),
                              height_cm=pl.when((pl.col("height_cm") > 100) & (pl.col("height_cm") < 250)).then(pl.col("height_cm")).otherwise(None)))
    conform(patients, "patients").write_parquet(OUT / "patients.parquet")

    # ---- icustays with episodes
    icu = icu.join(oc.join(sids, on="trajectory_id").select("subject_id", "died", "death_time", "hospital_discharge_time"), on="subject_id", how="left")
    icu = icu.sort("subject_id", "intime").with_columns(
        gap=(pl.col("intime") - pl.col("outtime").shift(1).over("subject_id")).dt.total_hours())
    icu = icu.with_columns(new_ep=(pl.col("gap").is_null() | (pl.col("gap") > 48)).cast(pl.Int32))
    icu = icu.with_columns(episode=pl.col("new_ep").cum_sum().over("subject_id"))
    ep = icu.group_by("subject_id", "episode").agg(pl.col("intime").min().alias("hosp_admit_time"),
                                                   pl.col("outtime").max().alias("ep_out"))
    last_ep = ep.group_by("subject_id").agg(pl.col("episode").max().alias("last_ep"))
    icu = icu.join(ep, on=["subject_id", "episode"]).join(last_ep, on="subject_id")
    icu = icu.with_columns(
        hosp_discharge_time=pl.when((pl.col("episode") == pl.col("last_ep")) & pl.col("hospital_discharge_time").is_not_null() & (pl.col("hospital_discharge_time") >= pl.col("ep_out") - pl.duration(days=1)))
        .then(pl.col("hospital_discharge_time")).otherwise(pl.col("ep_out")),
        stay_id=pl.col("stay_id_int"))
    icu = icu.with_columns(in_hospital_death=(pl.col("death_time").is_not_null()
                                              & (pl.col("death_time") <= pl.col("hosp_discharge_time") + pl.duration(days=1))))
    conform(icu, "icustays").write_parquet(OUT / "icustays.parquet")
    icu_h = pl.read_parquet(OUT / "icustays.parquet")
    first_in = icu_h.group_by("subject_id").agg(pl.col("intime").min().alias("first_intime"))
    last_dc = icu_h.group_by("subject_id").agg(pl.col("hosp_discharge_time").max().alias("last_dc"))

    # ---- diagnoses
    dx = (_read("diagnoses").join(sids, on="trajectory_id").join(first_in, on="subject_id").join(last_dc, on="subject_id")
          .with_columns(
              icd10=pl.col("icd10").str.to_uppercase().str.replace_all(r"\.", "").str.strip_chars(),
              source=pl.col("source").replace_strict({"probl": "problem_list", "billi": "billing", "diagn": "encounter"}, default="encounter"))
          .with_columns(time=pl.when(pl.col("source") == "problem_list").then(pl.col("first_intime") - pl.duration(minutes=1)).otherwise(pl.col("last_dc")))
          .filter(pl.col("icd10").str.len_chars() >= 3))
    conform(dx, "diagnoses").write_parquet(OUT / "diagnoses.parquet")

    # ---- labs
    labs = (pl.scan_parquet(MGB_TABLES / "labs.parquet").join(sids.lazy(), on="trajectory_id")
            .join(smap.lazy(), left_on="stay_id", right_on="stay_id_str", how="left")
            .rename({"charttime": "time", "valuenum": "value"})
            .with_columns(stay_id=pl.col("stay_id_int"))
            .filter(pl.col("time").is_not_null() & pl.col("concept").is_in(LAB_CONCEPTS)))
    # unit fixes: troponin 'GEN 5'/'ng/L' are hs-troponin in ng/L; plain = ng/mL? keep as-is (same concept, mixed) -> drop nothing.
    labs = clip_ranges(labs)
    conform(labs, "labs").sink_parquet(OUT / "labs.parquet")

    # ---- vitals (195M rows, lazy)
    vit = (pl.scan_parquet(MGB_TABLES / "vitals.parquet").join(sids.lazy(), on="trajectory_id")
           .join(smap.lazy(), left_on="stay_id", right_on="stay_id_str", how="left")
           .rename({"charttime": "time", "valuenum": "value"})
           .with_columns(stay_id=pl.col("stay_id_int"))
           .filter(pl.col("time").is_not_null() & pl.col("concept").is_in(VITAL_CONCEPTS)))
    vit = clip_ranges(vit)
    conform(vit, "vitals").sink_parquet(OUT / "vitals.parquet")

    # ---- ventilation
    vent = (pl.scan_parquet(MGB_TABLES / "ventilation.parquet").join(sids.lazy(), on="trajectory_id")
            .join(smap.lazy(), left_on="stay_id", right_on="stay_id_str", how="left")
            .rename({"charttime": "time"})
            .with_columns(stay_id=pl.col("stay_id_int"),
                          num=pl.col("value").cast(pl.Float64, strict=False))
            .filter(pl.col("time").is_not_null())
            .with_columns(
                value=pl.when(pl.col("concept") == "vent_mode").then(None)
                .when((pl.col("concept") == "fio2_setting") & (pl.col("num") <= 1.0)).then(pl.col("num") * 100)
                .otherwise(pl.col("num")),
                text=pl.when(pl.col("concept") == "vent_mode").then(pl.col("value").str.to_uppercase().str.strip_chars()).otherwise(None))
            .filter((pl.col("concept") == "vent_mode") | pl.col("value").is_not_null()))
    vent_txt = vent.filter(pl.col("concept") == "vent_mode")
    vent_num = clip_ranges(vent.filter(pl.col("concept") != "vent_mode")).filter(~((pl.col("concept") == "mech_vent_flag") & ~pl.col("value").is_in([0.0, 1.0])))
    vent = pl.concat([vent_num, vent_txt])
    conform(vent, "ventilation").sink_parquet(OUT / "ventilation.parquet")

    # ---- medications (+ vasopressor rates)
    wt = patients.select("subject_id", "weight_kg")
    med = (_read("medications").join(sids, on="trajectory_id").join(smap, left_on="stay_id", right_on="stay_id_str", how="left")
           .join(wt, on="subject_id", how="left")
           .rename({"charttime": "time"}).with_columns(stay_id=pl.col("stay_id_int"), drug=pl.col("drug").str.to_lowercase().str.strip_chars(),
                                                     weight_kg=pl.col("weight_kg").fill_null(80.0)))

    def conc_mcg_per_ml(raw: str | None) -> float | None:
        if not raw:
            return None
        try:
            s = json.loads(raw).get("strength") or ""
        except Exception:
            s = ""
        s = s.replace(",", "")
        m = re.search(r"([\d.]+)\s*(mcg|mg|units?)\s*/\s*([\d.]*)\s*m[lL]", s, re.I)
        if not m:
            return None
        amt, unit, vol = float(m.group(1)), m.group(2).lower(), float(m.group(3) or 1)
        if unit == "mg":
            amt *= 1000.0
        return amt / vol  # mcg/mL (or units/mL for vasopressin)

    # mL/hr administration rows carry no strength; the ORDER rows (JSON dose_raw, null charttime,
    # placeholder trajectory_id 0000000000) do. Build a per-drug median concentration from the RAW
    # table (before the subject join drops the placeholder rows) and apply it to every mL/hr row.
    raw_med = _read("medications", cols=["drug", "dose_raw"]).with_columns(drug=pl.col("drug").str.to_lowercase().str.strip_chars())
    raw_med = raw_med.with_columns(conc_json=pl.col("dose_raw").map_elements(conc_mcg_per_ml, return_dtype=pl.Float64))
    drug_med = raw_med.group_by("drug").agg(pl.col("conc_json").median().alias("conc_default"))
    med = (med.join(drug_med, on="drug", how="left").with_columns(conc=pl.col("conc_default"))
           .filter(pl.col("time").is_not_null()))
    print("concentration defaults (mcg/mL or units/mL):", drug_med.filter(pl.col("conc_default").is_not_null()).to_dicts())
    du = pl.col("dose_unit").str.to_lowercase()
    is_vaso = pl.col("category") == "vasopressor"
    rate = (pl.when(du == "mcg/kg/min").then(pl.col("dose_value"))
            .when(du == "mcg/min").then(pl.col("dose_value") / pl.col("weight_kg"))
            .when(du == "ml/hr").then(pl.col("dose_value") * pl.col("conc") / 60.0 / pl.col("weight_kg"))
            .otherwise(None))
    vp_rate = (pl.when(du == "units/min").then(pl.col("dose_value"))
               .when(du == "units/hr").then(pl.col("dose_value") / 60.0)
               .when(du == "ml/hr").then(pl.col("dose_value") * pl.col("conc") / 60.0)
               .otherwise(None))
    med = med.with_columns(rate_mcg_kg_min=pl.when(is_vaso & (pl.col("drug") == "vasopressin")).then(vp_rate)
                           .when(is_vaso).then(rate).otherwise(None))
    med = med.with_columns(rate_mcg_kg_min=pl.when(pl.col("rate_mcg_kg_min") < 0).then(None).otherwise(pl.col("rate_mcg_kg_min")))
    conform(med, "medications").write_parquet(OUT / "medications.parquet")
    print("DONE", {t: pl.scan_parquet(OUT / f"{t}.parquet").select(pl.len()).collect().item() for t in ["patients", "icustays", "diagnoses", "labs", "vitals", "ventilation", "medications"]})
    v = pl.read_parquet(OUT / "medications.parquet").filter(pl.col("category") == "vasopressor")
    print("vaso rate coverage:", v["rate_mcg_kg_min"].is_not_null().mean())
    print(v.group_by("drug").agg(pl.len(), pl.col("rate_mcg_kg_min").median().alias("median_rate"), pl.col("rate_mcg_kg_min").is_not_null().mean().alias("coverage")).sort("len", descending=True))


if __name__ == "__main__":
    main()
