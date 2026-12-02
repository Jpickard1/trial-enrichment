"""
Step 1 (eICU) -- SOFA trajectory core.

Vendors the SOFA scoring from prism_pipeline_v2/sofa.py (identical thresholds
for resp/coag/liver/renal) and extends it with:
  * CNS organ from GCS (absent in EHRSHOT),
  * vent-aware respiratory scoring (eICU has true ventilation records),
  * dose-based cardiovascular scoring (eICU has vasopressor infusion rates).

Daily 'worst' aggregation + forward-fill (limit 2 days) + explicit
observed/forward-filled flags, mirroring the EHRSHOT pipeline.

Parallelised per-admission with joblib (200k ICU stays).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import eicu_sofa_config as C


# ---------------------------------------------------------------------------
# Component scorers
# ---------------------------------------------------------------------------

def _score_resp(pf: float | None, on_vent: bool) -> int:
    """Respiratory SOFA from P/F ratio + ventilation (prompt table)."""
    if pf is None or (isinstance(pf, float) and np.isnan(pf)):
        return 2 if on_vent else 0
    if pf >= 400:
        base = 0
    elif pf >= 300:
        base = 1
    elif pf >= 200:
        base = 2
    elif pf >= 100:
        base = 3 if on_vent else 2
    else:
        base = 4 if on_vent else 3
    return max(base, 2) if on_vent else base


def _score_coag(plt: float | None) -> int:
    if plt is None or np.isnan(plt):
        return 0
    for thr, sc in C.SOFA_THRESHOLDS["coag"]:
        if plt < thr:
            return sc
    return 0


def _score_liver(bili: float | None) -> int:
    if bili is None or np.isnan(bili):
        return 0
    for thr, sc in C.SOFA_THRESHOLDS["liver"]:
        if bili >= thr:
            return sc
    return 0


def _score_renal(cr: float | None, uo_daily: float | None) -> int:
    # LABEL DEFINITION: creatinine-only renal SOFA (urine output dropped) so all
    # three sites (MIMIC / eICU / MGB) share one label definition. MGB has no
    # urine_output source, so it was always creatinine-only; this makes MIMIC and
    # eICU match. urine_output REMAINS a bedside feature (its 9 encodings stay in
    # the feature matrix) -- only the SOFA LABEL no longer uses it. `uo_daily` is
    # accepted for call-site compatibility but intentionally ignored.
    cr_score = 0
    if cr is not None and not np.isnan(cr):
        for thr, sc in C.SOFA_THRESHOLDS["renal"]:
            if cr >= thr:
                cr_score = sc
                break
    return cr_score


def _score_cns(gcs: float | None) -> int:
    if gcs is None or np.isnan(gcs):
        return 0
    for thr, sc in C.SOFA_THRESHOLDS["cns"]:
        if gcs < thr:
            return sc
    return 0


def _drug_points(drug: str, dose: float) -> int:
    """SOFA cardiovascular points for one active agent given mcg/kg/min dose
    (NaN dose -> presence-based fallback)."""
    has_dose = dose is not None and not np.isnan(dose)
    if drug in ("norepinephrine", "epinephrine"):
        if not has_dose:
            return C.VASO_PRESENCE_FLOOR        # 3
        return 4 if dose > C.VASO_CATECHOLAMINE_CUT else 3
    if drug == "dopamine":
        if not has_dose:
            return 2                            # presence -> low-dose assumption
        if dose > C.VASO_DOPAMINE_HIGH:
            return 4
        if dose > C.VASO_DOPAMINE_LOW:
            return 3
        return 2
    if drug in ("dobutamine", "milrinone"):
        return 2
    # vasopressin / phenylephrine: presence floor
    return C.VASO_PRESENCE_FLOOR


def _score_cardio(map_val: float | None, day_vaso: dict[str, float]) -> int:
    vaso_score = 0
    for drug, dose in day_vaso.items():
        vaso_score = max(vaso_score, _drug_points(drug, dose))
    map_score = 0
    if map_val is not None and not np.isnan(map_val):
        if map_val < C.CARDIO_MAP_THRESHOLD:
            map_score = 1
    return max(vaso_score, map_score)


# ---------------------------------------------------------------------------
# Daily aggregation (worst-direction per measure)
# ---------------------------------------------------------------------------

_WORST_AGG = {
    "pao2": "min", "fio2": "max", "spo2": "min",
    "platelets": "min", "bilirubin": "max", "map": "min",
    "creatinine": "max", "urine_output": "sum", "gcs": "min",
}


def _aggregate_daily_worst(meas: pd.DataFrame, admit, discharge) -> pd.DataFrame:
    if meas.empty:
        return pd.DataFrame()
    meas = meas.copy()
    meas["day"] = meas["time"].dt.normalize()
    meas = meas[(meas["time"] >= admit) & (meas["time"] <= discharge)]
    if meas.empty:
        return pd.DataFrame()
    parts = []
    for name, sub in meas.groupby("measure", observed=True):
        fn = _WORST_AGG.get(str(name), "last")
        parts.append(sub.groupby("day")["value"].agg(fn).rename(name))
    return pd.concat(parts, axis=1) if parts else pd.DataFrame()


# ---------------------------------------------------------------------------
# Per-admission trajectory
# ---------------------------------------------------------------------------

def compute_sofa_trajectory(meas, admit, discharge, vaso, vent_days_set):
    days = pd.date_range(admit.normalize(), discharge.normalize(), freq="D")
    admit_day = admit.normalize()

    daily = _aggregate_daily_worst(meas, admit, discharge)
    if daily.empty:
        daily = pd.DataFrame(index=days)
    else:
        daily = daily.reindex(days)

    is_measured = daily.notna()
    daily_ff = daily.ffill(limit=C.FORWARD_FILL_LIMIT_DAYS)

    # vasopressor: per day, max dose per drug
    vaso_by_day: dict[pd.Timestamp, dict[str, float]] = {}
    if vaso is not None and not vaso.empty:
        vp = vaso.copy()
        vp = vp[(vp["time"] >= admit) & (vp["time"] <= discharge)]
        if not vp.empty:
            vp["day"] = vp["time"].dt.normalize()
            for (day, drug), grp in vp.groupby(["day", "drug"]):
                vaso_by_day.setdefault(day, {})[drug] = grp["dose"].max()  # NaN if all NaN

    records = []
    for day in days:
        icu_day = (day - admit_day).days
        row = daily_ff.loc[day] if day in daily_ff.index else pd.Series(dtype=float)
        mrow = is_measured.loc[day] if day in is_measured.index else pd.Series(dtype=bool)

        def g(c):
            return row.get(c, np.nan)

        def measured(c):
            return bool(mrow.get(c, False))

        on_vent = icu_day in vent_days_set
        day_vaso = vaso_by_day.get(day, {})

        # Respiratory P/F (fall back to SpO2/FiO2)
        pao2, fio2, spo2 = g("pao2"), g("fio2"), g("spo2")
        pf, resp_meas = None, False
        if pd.notna(pao2) and pd.notna(fio2) and fio2 > 0:
            frac = fio2 / 100.0 if fio2 > 1 else fio2
            pf = pao2 / frac
            resp_meas = measured("pao2") or measured("fio2")
        elif pd.notna(spo2) and pd.notna(fio2) and fio2 > 0:
            frac = fio2 / 100.0 if fio2 > 1 else fio2
            pf = spo2 / frac
            resp_meas = measured("spo2") or measured("fio2")
        resp_meas = resp_meas or on_vent

        def rec(organ, score, raw_measured, raw_val):
            records.append({
                "day": day, "icu_day": icu_day, "organ": organ,
                "sofa_subscore": int(score),
                "is_measured": bool(raw_measured),
                "is_imputed": bool((not raw_measured) and pd.notna(raw_val)),
            })

        rec("resp", _score_resp(pf, on_vent), resp_meas, pf if pf is not None else np.nan)

        plt = g("platelets")
        rec("coag", _score_coag(plt), measured("platelets"), plt)

        bili = g("bilirubin")
        rec("liver", _score_liver(bili), measured("bilirubin"), bili)

        map_val = g("map")
        cardio = _score_cardio(map_val, day_vaso)
        rec("cardio", cardio, measured("map") or bool(day_vaso), map_val)

        cr, uo = g("creatinine"), g("urine_output")
        rec("renal", _score_renal(cr, uo),
            measured("creatinine") or measured("urine_output"), cr)

        gcs = g("gcs")
        rec("cns", _score_cns(gcs), measured("gcs"), gcs)

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Batch driver (parallel)
# ---------------------------------------------------------------------------

def _worker(args):
    sid, vid, admit, discharge, meas, vaso, vent_set = args
    traj = compute_sofa_trajectory(meas, admit, discharge, vaso, vent_set)
    traj["subject_id"] = sid
    traj["visit_id"] = vid
    return traj


def build_sofa_trajectories(shard_dir, K, admissions, vasopressors,
                            vent_days, n_jobs=-1):
    """Memory-bounded driver: process one measurement shard (visit_id % K) at a
    time so peak memory ~ one shard.  Per-admission scoring is unchanged."""
    import eicu_shard

    vent_by: dict = {}
    if len(vent_days):
        for vid, grp in vent_days.groupby("visit_id"):
            vent_by[vid] = set(grp["icu_day"].tolist())

    has_vaso = len(vasopressors) > 0
    adm_shard = admissions["visit_id"].to_numpy() % K
    vaso_shard = (vasopressors["visit_id"].to_numpy() % K) if has_vaso else None

    out_parts = []
    for i in range(K):
        meas_i = pd.read_parquet(eicu_shard.shard_path(shard_dir, i))
        meas_by = dict(tuple(meas_i.groupby("visit_id")))
        vaso_by = {}
        if has_vaso:
            vaso_by = dict(tuple(vasopressors[vaso_shard == i].groupby("visit_id")))
        bat = admissions[adm_shard == i]
        work = [(r.subject_id, r.visit_id, r.admit_time, r.discharge_time,
                 meas_by.get(r.visit_id, _EMPTY_MEAS),
                 vaso_by.get(r.visit_id, _EMPTY_VASO),
                 vent_by.get(r.visit_id, set()))
                for r in bat.itertuples(index=False)]
        parts = Parallel(n_jobs=n_jobs, batch_size=400)(
            delayed(_worker)(w) for w in work)
        out_parts.append(pd.concat(parts, ignore_index=True))
        print(f"    SOFA shard {i + 1}/{K} ({len(bat):,} stays)", flush=True)
        del meas_i, meas_by, vaso_by, work, parts
    traj = pd.concat(out_parts, ignore_index=True)
    return traj.sort_values(["subject_id", "visit_id", "day", "organ"]).reset_index(drop=True)


_EMPTY_MEAS = pd.DataFrame(columns=["visit_id", "time", "measure", "value"])
_EMPTY_VASO = pd.DataFrame(columns=["visit_id", "time", "drug", "dose"])
