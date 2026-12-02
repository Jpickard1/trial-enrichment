#!/usr/bin/env python
"""Row-level flags on the sampled benchmark grid that the screening analyses need.

  si     suspected infection already established at t_k: a body-fluid culture and an antibiotic
         in the Sepsis-3 pairing window (antibiotic within 72 h after the culture, or culture
         within 24 h after the antibiotic; Seymour et al. 2016), onset = the earlier of the two,
         with onset in [hospital admission or intime - 48 h, t_k].  Surveillance screens (MRSA
         nares, VRE rectal) are not cultures for this purpose.
  kdigo  KDIGO stage >= 1 by creatinine at t_k: last creatinine at or before t_k is >= 0.3 mg/dL
         above the lowest value in (t_k - 48 h, t_k], or >= 1.5 x the lowest in (t_k - 7 d, t_k].
         The urine-output criterion is not used (the renal label is creatinine-only too).
Everything reads data stamped at or before t_k only.

Culture sources: MGB delivery microbiology.parquet; MIMIC-IV hosp/microbiologyevents; eICU-CRD
microLab plus the culture entries of the treatment table (see `cultures`).  Both eICU-CRD sources
are charted by a minority of hospitals, so `si` is a lower bound there.
Out: BENCH_ROOT/sofa/<site>/aux_flags.parquet (subject_id, stay_id, k, si, kdigo, cr_last, cr_min48)
Run: conda run -n bench python aux_flags.py <site>
"""
from __future__ import annotations
import sys
import polars as pl
from common import BENCH_ROOT, MGB_TABLES, MIMIC_RAW, EICU_RAW, site_dir
from probe_eval import load_grid

EICU_TREATMENT_CULTURE = r"\|cultures(\||$)"     # a culture entry, not the "cultures / immuno-assays" category alone
BODY = "BLOOD|URINE|FLUID|WOUND|TISSUE|CSF|RESPIRATORY|SPUTUM|BRONCH|ANAEROBIC|FUNGAL|TIP|SURGICAL|STOOL|ABSCESS"


def cultures(site: str) -> pl.DataFrame:
    hd = BENCH_ROOT / "harmonized" / site
    if site == "mgb":
        m = pl.read_parquet(MGB_TABLES / "microbiology.parquet").filter(
            pl.col("test").str.contains("CULTURE") & pl.col("test").str.contains(BODY) & ~pl.col("test").str.contains("MRSA|VRE|SCREEN"))
        sm = pl.read_parquet(hd / "subject_map.parquet")
        return m.join(sm, on="trajectory_id").select("subject_id", time=pl.col("charttime").cast(pl.Datetime("us")))
    if site == "mimic":
        m = pl.read_csv(MIMIC_RAW / "hosp" / "microbiologyevents.csv.gz", columns=["subject_id", "chartdate", "charttime", "spec_type_desc"],
                        schema_overrides={"charttime": pl.String, "chartdate": pl.String})
        m = m.filter(~pl.col("spec_type_desc").fill_null("").str.contains("SCREEN|IMMUNOLOGY|SEROLOGY"))
        t = pl.coalesce(pl.col("charttime"), pl.col("chartdate")).str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False).cast(pl.Datetime("us"))
        return m.select("subject_id", time=t).drop_nulls()
    # eICU-CRD: microLab (a culture with a taken-time; 2,923 stays) plus the treatment table's
    # culture entries ("...|cultures" or "...|cultures|<specimen>"; 17,511 stays), stamped at
    # treatmentoffset.  A treatment entry records that a culture was ordered/charted, not a
    # specimen time and not a result, and carries no surveillance-screen flag; antigen tests,
    # toxin assays and serology under "cultures / immuno-assays" are excluded by the pattern.
    icu = pl.read_parquet(hd / "icustays.parquet").select("subject_id", "stay_id", "intime")
    m = (pl.read_csv(EICU_RAW / "microLab.csv.gz", columns=["patientunitstayid", "culturetakenoffset"])
           .select("patientunitstayid", off="culturetakenoffset"))
    tr = (pl.read_csv(EICU_RAW / "treatment.csv.gz", columns=["patientunitstayid", "treatmentoffset", "treatmentstring"])
            .filter(pl.col("treatmentstring").str.to_lowercase().str.contains(EICU_TREATMENT_CULTURE))
            .select("patientunitstayid", off="treatmentoffset"))
    return (pl.concat([m, tr]).join(icu, left_on="patientunitstayid", right_on="stay_id")
              .select("subject_id", time=pl.col("intime") + pl.duration(minutes=pl.col("off"))))


def main(site: str) -> None:
    hd = BENCH_ROOT / "harmonized" / site
    g = load_grid(site).select("subject_id", "stay_id", "k", "prediction_time")
    subs = g["subject_id"].unique()
    icu = pl.read_parquet(hd / "icustays.parquet").select("stay_id", "intime", "hosp_admit_time")
    g = g.join(icu, on="stay_id").with_columns(
        lo=pl.min_horizontal(pl.col("hosp_admit_time").fill_null(pl.col("intime")), pl.col("intime") - pl.duration(hours=48)))

    cu = cultures(site).filter(pl.col("subject_id").is_in(subs.implode())).unique().rename({"time": "c"})
    ab = (pl.read_parquet(hd / "medications.parquet").filter((pl.col("category") == "antibiotic") & pl.col("subject_id").is_in(subs.implode()))
            .select("subject_id", a=pl.col("time").dt.truncate("1h")).unique())
    pair = (cu.join(ab, on="subject_id")
              .filter(((pl.col("a") >= pl.col("c")) & (pl.col("a") <= pl.col("c") + pl.duration(hours=72)))
                      | ((pl.col("c") > pl.col("a")) & (pl.col("c") <= pl.col("a") + pl.duration(hours=25))))   # +1 h: `a` is hour-floored
              .select("subject_id", onset=pl.max_horizontal("c", "a"), start=pl.min_horizontal("c", "a")))
    # `onset` is when BOTH elements are on record, i.e. the first moment a bedside rule could know.
    si = (g.join(pair, on="subject_id").filter((pl.col("onset") <= pl.col("prediction_time")) & (pl.col("start") >= pl.col("lo")))
           .select("stay_id", "k").unique().with_columns(si=pl.lit(True)))

    cr = (pl.read_parquet(hd / "labs.parquet").filter((pl.col("concept") == "creatinine") & pl.col("subject_id").is_in(subs.implode()))
            .select("subject_id", "time", "value"))
    j = g.select("subject_id", "stay_id", "k", "prediction_time").join(cr, on="subject_id").filter(
        (pl.col("time") <= pl.col("prediction_time")) & (pl.col("time") > pl.col("prediction_time") - pl.duration(days=7)))
    in48 = pl.col("time") > pl.col("prediction_time") - pl.duration(hours=48)
    k = j.sort("time").group_by("stay_id", "k").agg(cr_last=pl.col("value").last(), cr_last_t=pl.col("time").last(),
                                                    cr_min48=pl.col("value").filter(in48).min(), cr_min7d=pl.col("value").min())
    # the last value has to fall in the 48 h window for the 0.3 rise to be a 48 h rise
    k = k.join(g.select("stay_id", "k", "prediction_time"), on=["stay_id", "k"]).with_columns(
        kdigo=((pl.col("cr_last_t") > pl.col("prediction_time") - pl.duration(hours=48)) & (pl.col("cr_last") - pl.col("cr_min48") >= 0.3))
              | (pl.col("cr_last") >= 1.5 * pl.col("cr_min7d")))
    out = (g.select("subject_id", "stay_id", "k").join(si, on=["stay_id", "k"], how="left")
            .join(k.select("stay_id", "k", "kdigo", "cr_last", "cr_min48"), on=["stay_id", "k"], how="left")
            .with_columns(pl.col("si").fill_null(False), pl.col("kdigo").fill_null(False)))
    assert out.height == g.height
    dst = site_dir("sofa", site) / "aux_flags.parquet"
    out.write_parquet(dst)
    st = out.group_by("stay_id").agg(pl.col("si").any())
    print(f"[{site}] cultures={cu.height} antibiotic-hours={ab.height}  rows si={out['si'].mean():.3f} kdigo={out['kdigo'].mean():.3f}  "
          f"stays with any si row={st['si'].mean():.3f} ({int(st['si'].sum())}/{st.height}) -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1])
