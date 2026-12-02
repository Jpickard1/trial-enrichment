"""PRISM-style tabular features at each sampled grid point (re-implementation of the PRISM feature
recipe from z01_harrydata/prism_mimic/shared_core/eicu_features.py on the 6h grid).

Per measure m in MEASURES (21 measures: 9 vitals + 12 labs):
  {m}_last, {m}_measured (0/1), {m}_hours_since, {m}_delta_24h (last - value 24h earlier),
  {m}_w24_min/max/mean/n (24h window), {m}_delta_baseline (last - first value of the stay)
  -> 9 columns per measure.  The former {m}_snapshot column was an exact copy of {m}_last, kept
  for name parity with the 231-column store; it was dropped on 2026-10-13 (249 -> 228 features,
  cardio 241 -> 220).
Static / history: age, sex_male, hours_since_icu_admission, n_obs_so_far (events so far in stay)
SOFA trajectory (from sofa6h): sofa_{o}_today, _prev, _delta, _max_so_far (6 organs), sofa_total_today,
  n_organs_dysf_today
Context: mech_vent (on_vent), vaso_active, per-agent vaso_* flags  -> EXCLUDED for the cardio target.
Output: BENCH_ROOT/features/prism/<site>.parquet aligned to the sampled grid rows.
        With --full: also BENCH_ROOT/features/prism_full/<site>.parquet, every label row of the site.
Run: python features_prism.py <site> [--full]
"""
from __future__ import annotations
import os
import sys
import numpy as np
import polars as pl
from common import BENCH_ROOT, ORGANS
from probe_eval import load_grid

MEASURES = {"vitals": ["heart_rate", "sbp", "dbp", "mbp", "spo2", "resp_rate", "temp_c", "gcs_total", "urine_output"],
            "labs": ["platelets", "creatinine", "bilirubin_total", "pao2", "hemoglobin", "hematocrit", "wbc", "albumin",
                     "sodium", "potassium", "glucose", "lactate"]}
SUBJECTS_PER_CHUNK = 4000     # full-grid build: subjects per pass of the event x grid-row joins
VASO = ["norepinephrine", "epinephrine", "dopamine", "dobutamine", "vasopressin", "phenylephrine", "milrinone"]


def asof_last(grid: pl.DataFrame, ev: pl.DataFrame, name: str, at: str = "prediction_time") -> pl.DataFrame:
    """last value & time at or before grid[at], per subject."""
    g = grid.select("row", "subject_id", pl.col(at).alias("t")).sort("t")
    e = ev.select("subject_id", "time", "value").sort("time")
    j = g.join_asof(e, left_on="t", right_on="time", by="subject_id", strategy="backward")
    return j.select("row", pl.col("value").alias(f"{name}_last"), ((pl.col("t") - pl.col("time")).dt.total_seconds() / 3600).alias(f"{name}_hours_since"))


def _measures(site: str, feats: pl.DataFrame, events: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Add the 9 per-measure encodings (+ the per-measure count used for n_obs_so_far) to `feats`."""
    for m, ev in events.items():
        last = asof_last(feats, ev, m)
        prev = asof_last(feats.with_columns(t24=pl.col("prediction_time") - pl.duration(hours=24)), ev, m, at="t24").rename({f"{m}_last": f"{m}_last24", f"{m}_hours_since": "_drop"}).drop("_drop")
        # window stats over (t-24h, t]: join events to grid rows of the same stay with time in window
        w = (feats.select("row", "subject_id", "prediction_time").join(ev.select("subject_id", "time", "value"), on="subject_id")
             .filter((pl.col("time") > pl.col("prediction_time") - pl.duration(hours=24)) & (pl.col("time") <= pl.col("prediction_time")))
             .group_by("row").agg(pl.col("value").min().alias(f"{m}_w24_min"), pl.col("value").max().alias(f"{m}_w24_max"), pl.col("value").mean().alias(f"{m}_w24_mean"), pl.len().alias(f"{m}_w24_n")))
        # stay baseline: first value in stay
        base = (feats.select("row", "subject_id", "intime", "prediction_time").join(ev.select("subject_id", "time", "value"), on="subject_id")
                .filter((pl.col("time") >= pl.col("intime")) & (pl.col("time") <= pl.col("prediction_time")))
                .sort("time").group_by("row").agg(pl.col("value").first().alias(f"{m}_baseline"), pl.len().alias(f"{m}_n_so_far")))
        f = last.join(prev, on="row", how="left").join(w, on="row", how="left").join(base, on="row", how="left")
        f = f.with_columns((pl.col(f"{m}_last") - pl.col(f"{m}_last24")).alias(f"{m}_delta_24h"),
                           (pl.col(f"{m}_last") - pl.col(f"{m}_baseline")).alias(f"{m}_delta_baseline"),
                           pl.col(f"{m}_last").is_not_null().cast(pl.Float64).alias(f"{m}_measured")).drop(f"{m}_last24", f"{m}_baseline")
        feats = feats.join(f, on="row", how="left")
    return feats


def main(site: str, full: bool = False):
    """full=False: the sampled benchmark rows -> features/prism/<site>.parquet (as before).
    full=True : every label row of the site -> features/prism_full/<site>.parquet, built in
                subject chunks (the per-subject event x grid-row joins do not fit in memory for a
                whole cohort), plus features/prism/<site>.parquet as the sampled rows of that
                same table, so the two can never disagree."""
    hd = BENCH_ROOT / "harmonized" / site
    grid = load_grid(site, sampled_only=not full).with_row_index("row").with_columns(pl.col("row").cast(pl.Int64))
    icu = pl.read_parquet(hd / "icustays.parquet").select("stay_id", "intime")
    pt = pl.read_parquet(hd / "patients.parquet").select("subject_id", "age", sex_male=(pl.col("sex") == "M").cast(pl.Float64))
    feats = grid.select("row", "subject_id", "stay_id", "prediction_time", "k").join(icu, on="stay_id").join(pt, on="subject_id", how="left")
    feats = feats.with_columns(hours_since_icu_admission=(pl.col("prediction_time") - pl.col("intime")).dt.total_seconds() / 3600)
    n_chunks = max(1, -(-feats["subject_id"].n_unique() // SUBJECTS_PER_CHUNK)) if full else 1
    subj = feats.select("subject_id").unique()
    events: dict[str, dict[int, pl.DataFrame]] = {}
    for table, ms in MEASURES.items():
        ev_all = (pl.read_parquet(hd / f"{table}.parquet", columns=["subject_id", "time", "concept", "value"]).filter(pl.col("concept").is_in(ms))
                    .join(subj, on="subject_id", how="semi").with_columns(_c=pl.col("subject_id") % n_chunks))
        for m in ms:
            events[m] = {int(k[0]): v.drop("_c", "concept") for k, v in ev_all.filter(pl.col("concept") == m).partition_by("_c", as_dict=True).items()}
        del ev_all
    empty = pl.DataFrame(schema={"subject_id": pl.Int64, "time": pl.Datetime("us"), "value": pl.Float64})
    parts = []
    for c in range(n_chunks):
        fc = feats.filter(pl.col("subject_id") % n_chunks == c)
        parts.append(_measures(site, fc, {m: events[m].get(c, empty) for ms in MEASURES.values() for m in ms}))
        print(f"  [{site}] chunk {c + 1}/{n_chunks}: {fc.height} rows", flush=True)
    del events
    feats = pl.concat(parts).sort("row"); del parts
    for ms in MEASURES.values():
        for m in ms:
            print(f"  [{site}] {m}: coverage={feats[f'{m}_last'].is_not_null().mean():.3f}", flush=True)
    n_obs = pl.sum_horizontal([pl.col(f"{m}_n_so_far").fill_null(0) for ms in MEASURES.values() for m in ms]).alias("n_obs_so_far")
    feats = feats.with_columns(n_obs).drop([f"{m}_n_so_far" for ms in MEASURES.values() for m in ms])
    # SOFA trajectory + context from sofa6h
    s = pl.read_parquet(BENCH_ROOT / "sofa" / site / "sofa6h.parquet").sort("stay_id", "k")
    sc = []
    for o in ORGANS:
        c = pl.col(f"sofa_{o}")
        sc += [c.alias(f"sofa_{o}_today"), c.shift(1).over("stay_id").alias(f"sofa_{o}_prev"),
               (c - c.shift(1).over("stay_id")).alias(f"sofa_{o}_delta"), c.cum_max().over("stay_id").alias(f"sofa_{o}_max_so_far")]
    s = s.with_columns(sc).with_columns(
        sofa_total_today=pl.col("sofa_total"),
        n_organs_dysf_today=pl.sum_horizontal([(pl.col(f"sofa_{o}") >= 2).cast(pl.Int8) for o in ORGANS]),
        mech_vent=pl.col("on_vent").cast(pl.Float64), vaso_active=pl.col("on_vaso").cast(pl.Float64),
        **{f"vaso_{d}_flag": pl.col(f"vaso_{d}").is_not_null().cast(pl.Float64) for d in VASO})
    keep = ["stay_id", "k"] + [c for c in s.columns if c.startswith("sofa_") and c.split("_")[-1] in ("today", "prev", "delta", "far")] + ["n_organs_dysf_today", "mech_vent", "vaso_active"] + [f"vaso_{d}_flag" for d in VASO]
    feats = feats.join(s.select(keep), on=["stay_id", "k"], how="left").sort("row")
    assert feats.height == grid.height
    # BENCH_FLOOR_HOUR=1 (see probe_eval.load_grid) gives PRISM the same cut the hour-binned
    # foundation-model streams get; that copy is a sensitivity analysis and is kept apart.
    floor = os.environ.get("BENCH_FLOOR_HOUR", "") == "1"
    feats = feats.drop("intime")
    if full:
        assert not floor, "the full-grid build is for the uncut features only"
        out = BENCH_ROOT / "features" / "prism_full"; out.mkdir(parents=True, exist_ok=True)
        feats.write_parquet(out / f"{site}.parquet")
        print(f"[{site}] features: {feats.width} cols x {feats.height} rows -> {out / f'{site}.parquet'}")
        feats = (feats.join(grid.select("row", "sampled"), on="row").filter(pl.col("sampled")).drop("sampled", "row")
                      .with_row_index("row").with_columns(pl.col("row").cast(pl.Int64)))
        g = load_grid(site)
        assert feats.height == g.height and feats["stay_id"].equals(g["stay_id"]) and feats["k"].equals(g["k"])
    out = BENCH_ROOT / "features" / ("prism_floorhr" if floor else "prism"); out.mkdir(parents=True, exist_ok=True)
    feats.write_parquet(out / f"{site}.parquet")
    print(f"[{site}] features: {feats.width} cols x {feats.height} rows -> {out / f'{site}.parquet'}")


if __name__ == "__main__":
    main(sys.argv[1], full="--full" in sys.argv[2:])
