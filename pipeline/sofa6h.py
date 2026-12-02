#!/usr/bin/env python
"""SOFA sub-scores on a 6-hour grid for every ICU stay, from the harmonized tables.

Grid: t_k = intime + 6h*k, k = 0..K (t_k <= outtime).  Score at t_k uses the standard 24h
look-back window (t_k - 24h, t_k]  (worst value in window), implemented as 4 consecutive 6h bins.
Bin k covers (intime + 6h*k, intime + 6h*(k+1)]; the score at t_k aggregates bins k-4..k-1.
Events of the subject outside the ICU stay (stay_id null, e.g. ED / floor) are used too when they
fall in the window.

Components (Vincent 1996 thresholds):
  resp   : PaO2/FiO2 (PaO2 min, FiO2 max in window, FiO2 default 21% when no setting charted;
           if no PaO2, PaO2 is estimated from SpO2 min via Severinghaus, as in the MGB scorer);
           on_vent = mech_vent_flag==1 or any vent_mode charted in window.
           PF<100&vent 4 | PF<200&vent 3 | PF<300 2 | PF<400 1 | 0   (PF<200 w/o vent -> 2)
           P/F is rounded to 1 decimal before thresholding, so the cut-points are exact.
  coag   : platelets min   <20 4 | <50 3 | <100 2 | <150 1
  liver  : bilirubin max   >=12 4 | >=6 3 | >=2 2 | >=1.2 1
  cardio : MAP min & vasopressor max rate (mcg/kg/min):
           dopamine>15 | epi>0.1 | norepi>0.1 | phenylephrine>1            -> 4
           dopamine>5  | epi<=0.1 | norepi<=0.1 | phenylephrine<=1 | vasopressin any
           | vasopressor row with unknown rate                             -> 3
           dopamine<=5 | dobutamine any | milrinone any                    -> 2
           MAP<70 -> 1 ; else 0
  cns    : GCS total min   <6 4 | <10 3 | <13 2 | <15 1
  renal  : creatinine max  >=5 4 | >=3.5 3 | >=2 2 | >=1.2 1   (CREATININE ONLY -- the urine
           criterion is mL/24h and is not valid on a 6h bin; see _score_renal fix 2026-08-24)
Missing component -> null (no imputation); sofa_total = sum over non-null with n_comp recorded.

Output: BENCH_ROOT/sofa/<site>/sofa6h.parquet with subject_id, stay_id, k, t, sofa_* and the
raw window aggregates (useful as PRISM-style features).
Run: conda run -n medstab python sofa6h.py <site>
"""
from __future__ import annotations
import sys
import numpy as np
import polars as pl
from common import BENCH_ROOT, site_dir, GRID_STEP_H

STEP = f"{GRID_STEP_H}h"
WIN = 24 // GRID_STEP_H  # bins per 24h window
PF_DECIMALS = 1          # P/F precision used for scoring (see the respiratory block)


def _grid(icu: pl.DataFrame) -> pl.DataFrame:
    k_max = ((pl.col("outtime") - pl.col("intime")).dt.total_hours() // GRID_STEP_H).cast(pl.Int64)
    g = icu.select("subject_id", "stay_id", "intime", "outtime", k_max.alias("kmax"))
    g = g.with_columns(k=pl.int_ranges(0, pl.col("kmax") + 1)).explode("k")
    return g.with_columns(t=pl.col("intime") + pl.duration(hours=pl.col("k") * GRID_STEP_H)).drop("kmax")


def _binned(events: pl.LazyFrame, icu: pl.DataFrame, value_col: str, aggs: list[pl.Expr]) -> pl.LazyFrame:
    """Assign events to (stay, bin) for every stay of the subject whose [intime-24h, outtime] contains the event; aggregate."""
    st = icu.select("subject_id", pl.col("stay_id").alias("stay_id_st"), "intime", "outtime").lazy()
    e = (events.join(st, on="subject_id", how="inner", suffix="_st")
         .filter((pl.col("time") > pl.col("intime") - pl.duration(hours=24)) & (pl.col("time") <= pl.col("outtime")))
         .with_columns(bin=(((pl.col("time") - pl.col("intime")).dt.total_seconds() - 1) // (GRID_STEP_H * 3600)).cast(pl.Int64)))
    # bin -4..-1 are the pre-ICU bins; bin b covers (intime+6h*b, intime+6h*(b+1)]
    return e.group_by("stay_id_st", "bin").agg(aggs).rename({"stay_id_st": "stay_id"})


def _window(agg: pl.LazyFrame, grid: pl.DataFrame, col: str, how: str, win: int = WIN) -> pl.DataFrame:
    """Roll the per-bin aggregate `col` over the `win` bins preceding each grid point k
    (bins k-win..k-1; the default win=4 is the 24h window (t_k - 24h, t_k])."""
    # Expand to all (stay, bin) from -4..kmax-1 so rolling is positional
    bins = (grid.select("stay_id", "k").with_columns(bin=pl.col("k") - 1).drop("k"))
    pre = grid.select("stay_id").unique().join(pl.DataFrame({"bin": list(range(-WIN, 0))}), how="cross")
    full = pl.concat([bins, pre]).unique().sort("stay_id", "bin").lazy()
    full = full.join(agg.select("stay_id", "bin", col), on=["stay_id", "bin"], how="left")
    roll = {"min": pl.col(col).rolling_min(win, min_samples=1),
            "max": pl.col(col).rolling_max(win, min_samples=1),
            "sum": pl.col(col).rolling_sum(win, min_samples=1),
            "any": (pl.col(col).fill_null(0).rolling_max(win, min_samples=1) > 0)}[how]
    out = full.with_columns(roll.over("stay_id", order_by="bin").alias(col)).with_columns(k=pl.col("bin") + 1)
    return out.select("stay_id", "k", col).collect()


def severinghaus_po2(spo2: pl.Expr) -> pl.Expr:
    s = (spo2.clip(1, 99.5) / 100.0)
    # PaO2 = ( (1/S - 1)^-1 * 23400 )^(1/3) ... Severinghaus inverse: PO2 = (23400/(1/S - 1) ... solve cubic approx
    # Use the common closed form: PaO2 = ((S^-1 - 1)^-1 * 23400) ^ (1/3) is not exact; use Ellis 1989 inversion:
    a = 11700.0 / (1.0 / s - 1.0)
    b = (50.0 ** 3 + a ** 2).sqrt()
    return (a + b).pow(1.0 / 3.0) - (b - a).pow(1.0 / 3.0)


def main(site: str):
    hd = BENCH_ROOT / "harmonized" / site
    out_dir = site_dir("sofa", site)
    icu = pl.read_parquet(hd / "icustays.parquet").filter(pl.col("outtime") > pl.col("intime"))
    grid = _grid(icu)
    print(f"[{site}] stays={icu.height} grid points={grid.height}", flush=True)
    labs = pl.scan_parquet(hd / "labs.parquet"); vit = pl.scan_parquet(hd / "vitals.parquet")
    vent = pl.scan_parquet(hd / "ventilation.parquet"); med = pl.scan_parquet(hd / "medications.parquet")

    def lab_agg(concept, how):
        f = {"min": pl.col("value").min(), "max": pl.col("value").max(), "sum": pl.col("value").sum()}[how]
        return _binned(labs.filter(pl.col("concept") == concept).select("subject_id", "time", "value"), icu, "value", [f.alias(concept)])

    def vit_agg(concept, how):
        f = {"min": pl.col("value").min(), "max": pl.col("value").max(), "sum": pl.col("value").sum()}[how]
        return _binned(vit.filter(pl.col("concept") == concept).select("subject_id", "time", "value"), icu, "value", [f.alias(concept)])

    feats = grid.clone()
    specs = [
        ("pao2", lab_agg("pao2", "min"), "min"), ("platelets", lab_agg("platelets", "min"), "min"),
        ("bilirubin_total", lab_agg("bilirubin_total", "max"), "max"), ("creatinine", lab_agg("creatinine", "max"), "max"),
        ("mbp", vit_agg("mbp", "min"), "min"), ("spo2", vit_agg("spo2", "min"), "min"),
        ("gcs_total", vit_agg("gcs_total", "min"), "min"), ("urine_output", vit_agg("urine_output", "sum"), "sum"),
        ("fio2_setting", _binned(vent.filter(pl.col("concept") == "fio2_setting").select("subject_id", "time", "value"), icu, "value", [pl.col("value").max().alias("fio2_setting")]), "max"),
        ("on_vent", _binned(vent.filter(((pl.col("concept") == "mech_vent_flag") & (pl.col("value") == 1)) | (pl.col("concept") == "vent_mode")).select("subject_id", "time", pl.lit(1.0).alias("value")), icu, "value", [pl.col("value").max().alias("on_vent")]), "any"),
    ]
    vaso = med.filter(pl.col("category") == "vasopressor").select("subject_id", "time", "drug", "rate_mcg_kg_min")
    for drug in ["norepinephrine", "epinephrine", "dopamine", "dobutamine", "vasopressin", "phenylephrine", "milrinone"]:
        d = vaso.filter(pl.col("drug") == drug).with_columns(value=pl.col("rate_mcg_kg_min").fill_null(-1.0))  # -1 = on drug, unknown rate
        specs.append((f"vaso_{drug}", _binned(d.select("subject_id", "time", "value"), icu, "value", [pl.col("value").max().alias(f"vaso_{drug}")]), "max"))
    for name, agg, how in specs:
        w = _window(agg, grid, name, how)
        feats = feats.join(w, on=["stay_id", "k"], how="left")
        print(f"  [{site}] {name}: coverage={feats[name].is_not_null().mean():.3f}", flush=True)
    # Partial windows for the respiratory carry-over check (see `resp_carry_max` below): the part
    # of the window of s_{k+j} that is already on record at t_k is (t_k + 6j h - 24h, t_k], i.e.
    # the last WIN-j bins before grid point k, for j = 1..WIN-1.
    by_name = {name: (agg, how) for name, agg, how in specs}
    for j in range(1, WIN):
        for name in ("pao2", "spo2", "fio2_setting"):
            agg, how = by_name[name]
            w = _window(agg, grid, name, how, win=WIN - j).rename({name: f"{name}_c{j}"})
            feats = feats.join(w, on=["stay_id", "k"], how="left")

    f = feats
    # ---- respiratory
    def _pf(pao2: str, spo2: str, fio2_setting: str) -> pl.Expr:
        p = pl.when(pl.col(pao2).is_not_null()).then(pl.col(pao2)).otherwise(severinghaus_po2(pl.col(spo2)))
        return (p / (pl.col(fio2_setting).fill_null(21.0) / 100.0)).round(PF_DECIMALS)
    # P/F is rounded to 1 decimal before thresholding (2026-10-13).  po2 / (fio2 / 100) is not exact
    # in floating point, so a nominal P/F of exactly 300 (or 100/200/400) landed on either side of
    # a strict `<` depending on the operands: 119 of 2,568 MGB grid points at P/F == 300 scored 2
    # and the rest 1.  Rounding makes the boundary deterministic; 300.0 scores 1.
    pf = _pf("pao2", "spo2", "fio2_setting")
    onv = pl.col("on_vent").fill_null(False)
    resp = (pl.when(pf.is_null()).then(None)
            .when((pf < 100) & onv).then(4).when((pf < 200) & onv).then(3)
            .when(pf < 200).then(2).when(pf < 300).then(2).when(pf < 400).then(1).otherwise(0))
    coag = (pl.when(pl.col("platelets").is_null()).then(None).when(pl.col("platelets") < 20).then(4)
            .when(pl.col("platelets") < 50).then(3).when(pl.col("platelets") < 100).then(2).when(pl.col("platelets") < 150).then(1).otherwise(0))
    # Respiratory carry-over (2026-10-13).  s_{k+1..k+3} are 24h worst values whose windows still
    # overlap (t_k - 18h, t_k].  For the other organs a value already on record cannot turn a
    # sub-score that is < 2 at t_k into >= 2 later, but the respiratory score can: when the last
    # PaO2 ages out of the window the score switches to SpO2-derived PaO2, which may be lower, so
    # data at or before t_k alone could produce the "onset".  resp_carry_max is the largest
    # respiratory score those three future windows would be assigned from data at or before t_k
    # only (same PaO2 -> SpO2 switch, same FiO2 default, same rounding).  Ventilation is left out
    # because it only separates the tiers above 2, so the value is capped at 2; null when none of
    # the partial windows holds a PaO2 or SpO2.  make_labels.py removes a row from the respiratory
    # risk set when resp_carry_max >= 2.
    carry = []
    for j in range(1, WIN):
        pfj = _pf(f"pao2_c{j}", f"spo2_c{j}", f"fio2_setting_c{j}")
        carry.append(pl.when(pfj.is_null()).then(None).when(pfj < 300).then(2).when(pfj < 400).then(1).otherwise(0))
    resp_carry = pl.max_horizontal(carry).cast(pl.Float64)
    b = pl.col("bilirubin_total")
    liver = pl.when(b.is_null()).then(None).when(b >= 12).then(4).when(b >= 6).then(3).when(b >= 2).then(2).when(b >= 1.2).then(1).otherwise(0)
    g = pl.col("gcs_total")
    cns = pl.when(g.is_null()).then(None).when(g < 6).then(4).when(g < 10).then(3).when(g < 13).then(2).when(g < 15).then(1).otherwise(0)
    c = pl.col("creatinine")
    renal_c = pl.when(c.is_null()).then(None).when(c >= 5).then(4).when(c >= 3.5).then(3).when(c >= 2).then(2).when(c >= 1.2).then(1).otherwise(0)
    # Renal is CREATININE ONLY (paper, Table I footnote: "Renal failure is creatinine-only").
    # FIX 2026-08-24: the urine criterion used mL/24h thresholds (<500 -> 3, <200 -> 4) on a
    # 6h-binned sum, which fires almost always and inflated the renal event rate from 2.3% to
    # 29.3%. Urine output is still emitted as a feature/aggregate column, just not scored.
    renal = renal_c
    # ---- cardio
    ne, ep, dp, db, vp, ph, mi = [pl.col(f"vaso_{x}") for x in ["norepinephrine", "epinephrine", "dopamine", "dobutamine", "vasopressin", "phenylephrine", "milrinone"]]
    unknown = pl.any_horizontal([(x == -1.0) for x in [ne, ep, dp, ph]])
    c4 = (dp > 15) | (ep > 0.1) | (ne > 0.1) | (ph > 1.0)
    c3 = (dp > 5) | ((ep > 0) & (ep <= 0.1)) | ((ne > 0) & (ne <= 0.1)) | ((ph > 0) & (ph <= 1.0)) | vp.is_not_null() | unknown
    c2 = ((dp > 0) & (dp <= 5)) | db.is_not_null() | mi.is_not_null()
    mp = pl.col("mbp")
    cardio = (pl.when(c4.fill_null(False)).then(4).when(c3.fill_null(False)).then(3).when(c2.fill_null(False)).then(2)
              .when(mp.is_null()).then(None).when(mp < 70).then(1).otherwise(0))
    f = f.with_columns(sofa_resp=resp.cast(pl.Float64), sofa_coag=coag.cast(pl.Float64), sofa_liver=liver.cast(pl.Float64),
                       sofa_cardio=cardio.cast(pl.Float64), sofa_cns=cns.cast(pl.Float64), sofa_renal=renal.cast(pl.Float64),
                       pf_ratio=pf, on_vent=onv, resp_carry_max=resp_carry,
                       on_vaso=pl.any_horizontal([x.is_not_null() for x in [ne, ep, dp, db, vp, ph, mi]]))
    comps = [f"sofa_{o}" for o in ["resp", "coag", "liver", "cardio", "cns", "renal"]]
    f = f.with_columns(sofa_total=pl.sum_horizontal(comps), n_comp=pl.sum_horizontal([pl.col(cc).is_not_null() for cc in comps]))
    f = f.drop([f"{n}_c{j}" for j in range(1, WIN) for n in ("pao2", "spo2", "fio2_setting")])
    f = f.sort("subject_id", "stay_id", "k")
    f.write_parquet(out_dir / "sofa6h.parquet")
    print(f"[{site}] wrote {out_dir/'sofa6h.parquet'} rows={f.height}")
    print(f.select([pl.col(cc).is_not_null().mean().alias(cc + "_cov") for cc in comps] + [pl.col(cc).mean().alias(cc + "_mean") for cc in comps]).to_pandas().T)


if __name__ == "__main__":
    main(sys.argv[1])
