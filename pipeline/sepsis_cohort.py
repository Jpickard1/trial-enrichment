#!/usr/bin/env python
"""Suspected infection for every ICU stay, and its audit (sepsis-primary analysis, Phase 1).

Definition (Seymour et al., JAMA 2016, the Sepsis-3 derivation): a systemic antibiotic and a
body-fluid culture, where
    antibiotic first: a culture within 24 h after it, or
    culture first:    an antibiotic within 72 h after it;
onset = the EARLIER of the two events.  The first qualifying onset of the hospital encounter is
kept per stay: onset must fall in [min(hospital admission, ICU admission - 48 h), ICU discharge],
so suspicion raised in the ED or on the ward before ICU admission counts.

Per stay the file carries, for the full definition, two times:
    onset_full   Seymour onset, the earlier of the two events.  The standard definition; reported
                 in the audit and used for the SENSITIVITY row anchoring.
    known_full   the earliest moment a qualifying pair is entirely on record, i.e. the LATER of
                 its two events.  PRIMARY row anchoring uses this: a row at t_k is eligible only
                 if t_k >= known_full.  Anchoring on onset_full instead would admit rows up to
                 24 h (antibiotic first) or 72 h (culture first) before the second element
                 exists, which selects rows on information from their future.
                 MIMIC-IV antibiotic times come from prescriptions.starttime, which is on the
                 clock hour for every row; the anchor there uses antibiotic time + 1 h
                 (ABX_ANCHOR_LAG_H), so an hour-floored time cannot admit a row early.  The
                 pairing windows and onset_full use the recorded time, unchanged.  emar has
                 minute-level administration times but overlaps only 57% of MIMIC-IV ICU stays,
                 so it is not used.
and two antibiotics-only variants, neither of which is suspected infection in Seymour's sense:
    onset_abx      an antibiotic on at least 2 distinct calendar days within the ICU stay,
                   onset = first administration in the stay
    onset_abx_any  any antibiotic within the ICU stay, onset = first administration
                   (+ ABX_ANCHOR_LAG_H at MIMIC-IV, since rows are anchored on it)
At eICU-CRD the antibiotics-only variants attribute an antibiotic to a stay by its own stay_id
(medication.patientunitstayid), not by patient: eICU has no absolute dates, so times of
different stays of one patient are not on a common clock.
The sepsis-primary analysis uses the full definition at all three sites.  MGB (development) and
MIMIC-IV (external) have a microbiology table and an administration/prescription record.
eICU-CRD was excluded until 2026-10-13 because microLab alone gives the full definition to 0.1% of
stays.  It is now included on the SAME pairing rule and the SAME row anchoring (known_full), but
its two elements are proxies and cannot be matched exactly to the other sites:
    culture     microLab culture-taken times, plus treatment-table culture entries
                ("...|cultures[|specimen]") stamped at treatmentoffset.  The latter is a charted
                order, not a specimen time; no result, and no way to drop surveillance screens.
    antibiotic  medication-table orders (drugstartoffset = order start, not administration;
                non-systemic routes dropped) plus treatment-table antibacterial entries that are
                not marked prophylactic (no drug-level route; stamped at treatmentoffset).
    coverage    both tables are populated by a subset of hospitals, so a stay without a
                qualifying pair is "not documented", not "not infected".  The eICU-CRD sepsis
                subset is therefore a documentation-selected lower bound and its size is not
                comparable with the other two sites.
    encounter   eICU-CRD has no absolute dates.  Pairs are formed on the converter's synthetic
                clock, which keeps true spacing within one hospital stay and puts 30 days
                between hospital stays, so a pair can never span two hospital stays.
`onset_abx_any` is still carried as a labelled sensitivity analysis.  The antibiotics-only
variants are computed at every site so their disagreement with the full definition can be reported.

What could and could not be excluded:
    surveillance screens (MRSA nares, VRE rectal) and non-culture microbiology (serology,
      immunology) are not cultures here (see aux_flags.cultures);
    topical / ophthalmic / otic / irrigation / line-lock routes are excluded at MIMIC-IV
      (prescriptions.route) and eICU-CRD (medication.routeadmin).  The MGB delivery carries no
      route, so nothing is excluded there; its antibiotic list is restricted to systemic agents
      by name only;
    single-dose surgical prophylaxis cannot be excluded at any site (no indication field).  The
      2-calendar-day rule of the `abx` variant removes it by construction; the `full` variant
      relies on the paired culture.

Out: BENCH_ROOT/sepsis/<site>/suspected_infection.parquet   one row per ICU stay
     BENCH_ROOT/results/sepsis_primary/si_audit.csv          the audit table
Run: conda run -n bench python sepsis_cohort.py            (all three sites)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import polars as pl
from common import BENCH_ROOT, MIMIC_RAW, EICU_RAW, SITES, site_dir
from aux_flags import cultures

NON_SYSTEMIC = "OPHTH|TOPICAL|EYE|EAR|OTIC|IRRIG|LOCK|INHAL|NEB|VAGINAL|NASAL|DWELL"
MIMIC_NON_SYSTEMIC = ["LOCK", "OD", "OS", "OU", "IRR", "TP", "AD", "AS", "AU", "IH", "NEB", "VG", "NU", "DWELL", "LEFT EYE", "RIGHT EYE", "BOTH EYES", "IN", "ET"]
PRIMARY = {"mgb": "full", "mimic": "full", "eicu": "full"}    # eICU-CRD on the full definition since 2026-10-13, with proxies (docstring)
EICU_TREATMENT_ABX = "antibacterial"                          # treatment-table antibiotic entries; "prophylactic" ones are excluded
ABX_ANCHOR_LAG_H = {"mgb": 0, "mimic": 1, "eicu": 0}          # hours added to an antibiotic time when it anchors rows


def antibiotics(site: str) -> tuple[pl.DataFrame, str]:
    """(subject_id, stay_id, a) for systemic antibiotics, plus a note on what route filtering was possible."""
    ab = (pl.read_parquet(BENCH_ROOT / "harmonized" / site / "medications.parquet")
            .filter(pl.col("category") == "antibiotic").select("subject_id", "stay_id", "time", "drug"))
    n0 = ab.height
    if site == "mimic":
        rx = (pl.read_csv(MIMIC_RAW / "hosp" / "prescriptions.csv.gz", columns=["subject_id", "starttime", "route"],
                          schema_overrides={"starttime": pl.String, "route": pl.String})
                .with_columns(time=pl.col("starttime").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False).cast(pl.Datetime("us")))
                .drop_nulls("time"))
        # keep an administration unless EVERY prescription row at that subject-time is non-systemic
        ok = rx.filter(~pl.col("route").fill_null("").is_in(MIMIC_NON_SYSTEMIC)).select("subject_id", "time").unique()
        ab = ab.join(ok, on=["subject_id", "time"], how="semi")
    elif site == "eicu":
        icu = pl.read_parquet(BENCH_ROOT / "harmonized" / site / "icustays.parquet").select("stay_id", "intime")
        med = (pl.read_csv(EICU_RAW / "medication.csv.gz", columns=["patientunitstayid", "drugstartoffset", "routeadmin"],
                           schema_overrides={"routeadmin": pl.String}, infer_schema_length=100_000)
                 .filter(pl.col("routeadmin").fill_null("").str.to_uppercase().str.contains(NON_SYSTEMIC))
                 .join(icu, left_on="patientunitstayid", right_on="stay_id")
                 .select(stay_id=pl.col("patientunitstayid"), time=pl.col("intime") + pl.duration(minutes=pl.col("drugstartoffset"))).unique())
        ab = ab.join(med, on=["stay_id", "time"], how="anti")
        # plus the treatment table's therapeutic antibacterial entries, stamped at treatmentoffset
        tr = (pl.read_csv(EICU_RAW / "treatment.csv.gz", columns=["patientunitstayid", "treatmentoffset", "treatmentstring"])
                .with_columns(s=pl.col("treatmentstring").str.to_lowercase())
                .filter(pl.col("s").str.contains(EICU_TREATMENT_ABX) & ~pl.col("s").str.contains("prophylactic"))
                .join(pl.read_parquet(BENCH_ROOT / "harmonized" / site / "icustays.parquet").select("subject_id", "stay_id", "intime"),
                      left_on="patientunitstayid", right_on="stay_id")
                .select("subject_id", stay_id=pl.col("patientunitstayid"),
                        time=pl.col("intime") + pl.duration(minutes=pl.col("treatmentoffset")), drug=pl.lit("treatment-table antibacterial")))
        n_tr = tr.height
        ab = pl.concat([ab, tr.select(ab.columns)])
    if site == "eicu":
        note = f"{n0 - (ab.height - n_tr)} of {n0} medication-table antibiotic rows dropped for a non-systemic route; {n_tr} treatment-table antibacterial entries added (no route field)"
    else:
        note = f"{n0 - ab.height} of {n0} antibiotic rows dropped for a non-systemic route" if site != "mgb" else "no route field; nothing excluded"
    return ab.select("subject_id", "stay_id", a="time").unique(), note


def main() -> None:
    audit = []
    for site in SITES:
        icu = (pl.read_parquet(BENCH_ROOT / "harmonized" / site / "icustays.parquet")
                 .filter(pl.col("outtime") > pl.col("intime")).select("subject_id", "stay_id", "intime", "outtime", "hosp_admit_time")
                 .with_columns(lo=pl.min_horizontal(pl.col("hosp_admit_time").fill_null(pl.col("intime")), pl.col("intime") - pl.duration(hours=48))))
        ab_stay, note = antibiotics(site)
        ab = ab_stay.select("subject_id", "a").unique()
        lag = pl.duration(hours=ABX_ANCHOR_LAG_H[site])
        cu = cultures(site).unique().rename({"time": "c"})
        pair = (cu.join(ab, on="subject_id")
                  .filter(((pl.col("a") >= pl.col("c")) & (pl.col("a") <= pl.col("c") + pl.duration(hours=72)))
                          | ((pl.col("c") > pl.col("a")) & (pl.col("c") <= pl.col("a") + pl.duration(hours=24))))
                  .select("subject_id", onset=pl.min_horizontal("c", "a"), known=pl.max_horizontal(pl.col("c"), pl.col("a") + lag)).unique())
        # The pair must begin inside the encounter window; `known` may be later than `onset` but a
        # pair completed only after ICU discharge is of no use to any row of the stay.
        inwin = icu.join(pair, on="subject_id").filter((pl.col("onset") >= pl.col("lo")) & (pl.col("onset") <= pl.col("outtime")))
        full = inwin.group_by("stay_id").agg(onset_full=pl.col("onset").min(), known_full=pl.col("known").min())
        inab = (icu.join(ab_stay.select("stay_id", "a").drop_nulls().unique(), on="stay_id") if site == "eicu" else icu.join(ab, on="subject_id")
                ).filter((pl.col("a") >= pl.col("intime")) & (pl.col("a") <= pl.col("outtime")))
        per = inab.group_by("stay_id").agg(n_days=pl.col("a").dt.date().n_unique(), first_abx=pl.col("a").min())
        abx = per.filter(pl.col("n_days") >= 2).select("stay_id", onset_abx="first_abx")
        per = per.with_columns(onset_abx_any=pl.col("first_abx") + lag)      # anchors rows (sepsis_rows `abx_any`)
        out = (icu.join(full, on="stay_id", how="left").join(abx, on="stay_id", how="left")
                  .join(per.select("stay_id", "onset_abx_any"), on="stay_id", how="left")
                  .with_columns(in_primary=pl.lit(PRIMARY[site] is not None) & pl.col("known_full").is_not_null()))
        out.drop("lo").write_parquet(site_dir("sepsis", site) / "suspected_infection.parquet")

        d = out.to_pandas(); n = len(d)
        f, a = d.onset_full.notna().to_numpy(), d.onset_abx.notna().to_numpy()
        po = (f & a).sum() + (~f & ~a).sum()
        pe = f.mean() * a.mean() + (1 - f.mean()) * (1 - a.mean())
        anyab = d.onset_abx_any.notna().to_numpy()
        for name, col, m in (("full", "onset_full", f), ("abx", "onset_abx", a), ("abx_any", "onset_abx_any", anyab)):
            rel = (d.loc[m, col] - d.loc[m, "intime"]).dt.total_seconds() / 3600
            kn = (d.loc[m, "known_full"] - d.loc[m, "intime"]).dt.total_seconds() / 3600 if name == "full" else rel * np.nan
            gap = (d.loc[m, "known_full"] - d.loc[m, "onset_full"]).dt.total_seconds() / 3600 if name == "full" else rel * np.nan
            audit.append(dict(site=site, definition=name, primary=PRIMARY[site] == name, n_stays=n, n_si=int(m.sum()), pct_si=100 * m.mean(),
                              known_rel_icu_h_median=kn.median(), known_rel_icu_h_q25=kn.quantile(.25), known_rel_icu_h_q75=kn.quantile(.75),
                              pct_known_before_icu=100 * (kn < 0).mean() if name == "full" and m.any() else np.nan,
                              known_minus_onset_h_median=gap.median(), known_minus_onset_h_q75=gap.quantile(.75),
                              onset_rel_icu_h_median=rel.median(), onset_rel_icu_h_q25=rel.quantile(.25), onset_rel_icu_h_q75=rel.quantile(.75),
                              pct_onset_before_icu=100 * (rel < 0).mean() if m.any() else np.nan,
                              agreement_pct=100 * po / n, kappa=(po / n - pe) / (1 - pe), n_both=int((f & a).sum()),
                              n_full_only=int((f & ~a).sum()), n_abx_only=int((~f & a).sum()),
                              n_cultures=cu.height, n_antibiotic_times=ab.height, route_note=note))
        print(f"[{site}] stays={n} full={f.mean():.3f} abx={a.mean():.3f} agreement={po / n:.3f} ({note})", flush=True)
    res = BENCH_ROOT / "results" / "sepsis_primary"; res.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit).to_csv(res / "si_audit.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(audit).drop(columns=["route_note", "n_cultures", "n_antibiotic_times"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
