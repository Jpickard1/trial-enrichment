"""
Step 2 (eICU) -- next-day organ-dysfunction onset labels.

y_{k,t} = 1  if  sofa_k(t+1) >= 2  AND  sofa_k(t) < 2   (new onset)
At-risk denominator: organ-days functional today (sofa_k(t) < 2) with a
following day in the stay.  Identical definition to prism_pipeline_v2.

Emits:
  * a LONG label table [subject_id, visit_id, day, icu_day, organ, y,
    sofa_today, sofa_tomorrow]  -> consumed by features/model,
  * the WIDE eicu_labels.parquet [patientunitstayid, icu_day, label_*,
    at_risk_*]  -> per the spec.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import eicu_sofa_config as C

THR = C.DYSFUNCTION_THRESHOLD


def build_labels_long(traj: pd.DataFrame) -> pd.DataFrame:
    wide = traj.pivot_table(
        index=["subject_id", "visit_id", "day", "icu_day"],
        columns="organ", values="sofa_subscore", aggfunc="first").reset_index()
    wide = wide.sort_values(["subject_id", "visit_id", "icu_day"]).reset_index(drop=True)

    recs = []
    for (sid, vid), grp in wide.groupby(["subject_id", "visit_id"]):
        grp = grp.sort_values("icu_day").reset_index(drop=True)
        n = len(grp)
        for organ in C.ORGAN_SYSTEMS:
            if organ not in grp.columns:
                continue
            for i in range(n - 1):
                today = grp.loc[i, organ]
                tomorrow = grp.loc[i + 1, organ]
                if pd.isna(today) or today >= THR:
                    continue
                # FIX 2026-08-25: an unmeasured NEXT bin is not evidence of "no onset".
                # Sub-scores can now be NaN (resp with no P/F), so such rows are excluded
                # rather than silently labelled negative -- the same rule the benchmark uses.
                if pd.isna(tomorrow):
                    continue
                recs.append({
                    "subject_id": sid, "visit_id": vid,
                    "day": grp.loc[i, "day"], "icu_day": int(grp.loc[i, "icu_day"]),
                    "organ": organ, "y": int(tomorrow >= THR),
                    "sofa_today": int(today), "sofa_tomorrow": int(tomorrow),
                })
    cols = ["subject_id", "visit_id", "day", "icu_day", "organ", "y",
            "sofa_today", "sofa_tomorrow"]
    if not recs:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(recs).sort_values(
        ["subject_id", "visit_id", "icu_day", "organ"]).reset_index(drop=True)


def to_wide(labels_long: pd.DataFrame, traj: pd.DataFrame) -> pd.DataFrame:
    """WIDE per-(stay, day) label + at-risk flags for all organ-days that have
    a next day (the at-risk universe = today functional)."""
    # all organ-days that are 'today' (have a following day) come from labels_long
    base = (traj[["visit_id", "icu_day"]].drop_duplicates()
            .rename(columns={"visit_id": "patientunitstayid"}))
    lab = labels_long.rename(columns={"visit_id": "patientunitstayid"})
    out = base.copy()
    for organ in C.ORGAN_SYSTEMS:
        sub = lab[lab["organ"] == organ][["patientunitstayid", "icu_day", "y"]]
        sub = sub.rename(columns={"y": f"label_{organ}"})
        out = out.merge(sub, on=["patientunitstayid", "icu_day"], how="left")
        out[f"at_risk_{organ}"] = out[f"label_{organ}"].notna()
    return out.sort_values(["patientunitstayid", "icu_day"]).reset_index(drop=True)


def label_summary(labels_long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for organ in C.ORGAN_SYSTEMS:
        grp = labels_long[labels_long["organ"] == organ]
        n = len(grp)
        ev = int(grp["y"].sum())
        rows.append({
            "organ": organ, "n_at_risk": n, "n_events": ev,
            "event_rate": ev / n if n else np.nan,
            "n_patients": grp["subject_id"].nunique(),
            "ehrshot_event_rate": (C.EHRSHOT_RESULTS.get(organ) or {}).get("event_rate"),
        })
    return pd.DataFrame(rows)
