#!/usr/bin/env python
"""Row eligibility for the sepsis-primary analysis on the sampled benchmark grid (Phase 2).

A prediction row at t_k belongs to the sepsis cohort only once infection is suspected:
    sepsis          PRIMARY.  t_k >= known_full, the moment both the culture and the antibiotic
                    of a qualifying pair are on record (sepsis_cohort.py).  If that moment
                    precedes ICU admission, every row of the stay is eligible.
    sepsis_seymour  SENSITIVITY.  t_k >= onset_full, the earlier of the two events (the standard
                    Seymour onset).  Admits rows before the second element exists.
    sepsis_48h      SENSITIVITY.  The primary rows restricted to [known_full, known_full + 48 h].
    abx_any         SENSITIVITY, not suspected infection: t_k >= first antibiotic in the stay.
At eICU-CRD the `sepsis` flag uses proxy culture and antibiotic sources (sepsis_cohort.py).
Why rows and not stays: selecting a stay on a culture drawn on day 3 and then scoring its rows
from days 1 and 2 conditions those rows on future information, and a trial does not screen a
patient for a sepsis study before infection is suspected.

Nothing about labels, the at-risk definition, features, models or folds changes: this file only
says which existing rows are analysed.

Out: BENCH_ROOT/sepsis/<site>/rows.parquet                 stay_id, k and the four flags
     BENCH_ROOT/results/sepsis_primary/row_counts.csv       rows, stays, events per organ x horizon
Run: conda run -n bench python sepsis_rows.py
"""
from __future__ import annotations
import pandas as pd
import polars as pl
from common import BENCH_ROOT, ORGANS, SITES
from probe_eval import load_grid

SUBSETS = ["all", "sepsis", "sepsis_seymour", "sepsis_48h", "abx_any"]
MIN_EVENTS_24H = 100


def main() -> None:
    rows = []
    for site in SITES:
        g = load_grid(site)
        si = pl.read_parquet(BENCH_ROOT / "sepsis" / site / "suspected_infection.parquet").select(
            "stay_id", "onset_full", "known_full", "onset_abx_any")
        t = pl.col("prediction_time")
        f = (g.select("subject_id", "stay_id", "k", "prediction_time").join(si, on="stay_id", how="left")
               .with_columns(sepsis=(t >= pl.col("known_full")).fill_null(False),
                             sepsis_seymour=(t >= pl.col("onset_full")).fill_null(False),
                             sepsis_48h=((t >= pl.col("known_full")) & (t <= pl.col("known_full") + pl.duration(hours=48))).fill_null(False),
                             abx_any=(t >= pl.col("onset_abx_any")).fill_null(False)))
        assert f.height == g.height
        f.select("subject_id", "stay_id", "k", "sepsis", "sepsis_seymour", "sepsis_48h", "abx_any").write_parquet(
            BENCH_ROOT / "sepsis" / site / "rows.parquet")
        d = g.join(f.select("stay_id", "k", "sepsis", "sepsis_seymour", "sepsis_48h", "abx_any"), on=["stay_id", "k"]).with_columns(all=pl.lit(True))
        for sub in SUBSETS:
            s = d.filter(pl.col(sub))
            for organ in ORGANS:
                for h in (6, 24, 72):
                    y = s.filter(pl.col(f"y_{organ}_{h}h").is_not_null())
                    ev = int(y[f"y_{organ}_{h}h"].sum())
                    rows.append(dict(site=site, subset=sub, organ=organ, horizon_h=h, grid_rows=s.height, grid_stays=s["stay_id"].n_unique(),
                                     grid_subjects=s["subject_id"].n_unique(), at_risk_rows=y.height, at_risk_stays=y["stay_id"].n_unique(),
                                     events=ev, event_stays=y.filter(pl.col(f"y_{organ}_{h}h") == 1)["stay_id"].n_unique(),
                                     underpowered=bool(h == 24 and ev < MIN_EVENTS_24H)))
    out = BENCH_ROOT / "results" / "sepsis_primary"; out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows); df.to_csv(out / "row_counts.csv", index=False)
    pd.set_option("display.width", 250)
    print(df[(df.horizon_h == 24) & df.subset.isin(["all", "sepsis", "sepsis_seymour", "sepsis_48h"]) & (df.site != "eicu")]
          .pivot_table(index=["site", "organ"], columns="subset", values=["at_risk_rows", "at_risk_stays", "events"]).astype(int).to_string())
    print(df[df.site == "eicu"][df.horizon_h == 24].pivot_table(index="organ", columns="subset", values="events").astype(int).to_string())
    print(df.drop_duplicates(["site", "subset"])[["site", "subset", "grid_rows", "grid_stays", "grid_subjects"]].to_string(index=False))
    print("UNDERPOWERED (<100 events at 24 h):", df[df.underpowered & (df.subset != "all")][["site", "subset", "organ", "events"]].to_dict("records"))


if __name__ == "__main__":
    main()
