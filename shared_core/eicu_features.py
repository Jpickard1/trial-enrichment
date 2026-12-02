"""
Step 3 (eICU) -- feature engineering.

The per-admission builder is vendored verbatim from prism_pipeline_v2/features.py
so the 184 EHRSHOT features keep byte-identical names (cross-dataset parity).
The only change is the measure list: eICU adds 'gcs' (+9 columns, NaN in
EHRSHOT) via C.ALL_MEASURE_NAMES.  Per measure m (21 total) we emit 9 columns:
  {m}_last, {m}_measured, {m}_hours_since, {m}_delta_1d,
  {m}_roll3_min/max/mean, {m}_delta_baseline, {m}_snapshot
plus 4 static/history columns (age, sex_male, days_since_admission, n_obs_so_far)
=> 21*9 + 4 = 193 core features (184 shared with EHRSHOT + 9 gcs).

eICU-extra columns merged afterward (NaN/derivable in EHRSHOT):
  * SOFA-trajectory per organ: sofa_{o}_today, _prev, _delta, _max_so_far,
    plus sofa_total_today, n_organs_dysf_today
  * context: n_infusions, mech_vent, vaso_active + per-agent vaso_* flags
The vaso_* + vaso_active columns are EXCLUDED for the cardiovascular target
(leakage: vasopressors define the cardio label).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import eicu_sofa_config as C

ALL_MEASURE_NAMES = C.ALL_MEASURE_NAMES   # 21 measures incl. gcs
ROLLING_WINDOW = 3

ID_LABEL_COLS = {"subject_id", "visit_id", "day", "icu_day", "organ", "y",
                 "sofa_today", "sofa_tomorrow"}


# ---------------------------------------------------------------------------
# Per-admission feature builder  (vendored from prism_pipeline_v2)
# ---------------------------------------------------------------------------

def _build_admission_features(pt_meas, admit_time, discharge_time,
                              age_at_admit, sex_is_male, label_days):
    if pt_meas.empty or len(label_days) == 0:
        return pd.DataFrame()

    pt_meas = pt_meas.copy().sort_values("time")
    admit_day = admit_time.normalize()

    pre_mask = (pt_meas["time"] < admit_time) & (
        pt_meas["time"] >= admit_time - pd.Timedelta(days=365))
    pre_meas = pt_meas[pre_mask]
    baseline = {}
    if not pre_meas.empty:
        baseline = (pre_meas.sort_values("time").groupby("measure")["value"]
                    .last().to_dict())

    first_24h = pt_meas[(pt_meas["time"] >= admit_time)
                        & (pt_meas["time"] < admit_time + pd.Timedelta(hours=24))]
    snapshot = {}
    if not first_24h.empty:
        snapshot = (first_24h.sort_values("time").groupby("measure")["value"]
                    .last().to_dict())

    in_stay = pt_meas[(pt_meas["time"] >= admit_time)
                      & (pt_meas["time"] <= discharge_time)].copy()
    in_stay["day"] = in_stay["time"].dt.normalize()

    daily_last = in_stay.pivot_table(index="day", columns="measure",
                                     values="value", aggfunc="last")
    daily_count = in_stay.pivot_table(index="day", columns="measure",
                                      values="value", aggfunc="count").fillna(0)

    last_observed_time = {}
    records = []

    for day in sorted(label_days):
        feat = {}
        day_idx = (day - admit_day).days
        feat["age"] = age_at_admit
        feat["sex_male"] = sex_is_male
        feat["days_since_admission"] = day_idx
        obs_up_to = in_stay[in_stay["day"] <= day]
        feat["n_obs_so_far"] = len(obs_up_to)

        history = daily_last.loc[daily_last.index <= day]
        history_ff = history.ffill()

        for m in ALL_MEASURE_NAMES:
            cur_val = np.nan
            if m in history_ff.columns and day in history_ff.index:
                cur_val = history_ff.loc[day, m]
            feat[f"{m}_last"] = cur_val

            measured_today = False
            if m in daily_count.columns and day in daily_count.index:
                measured_today = daily_count.loc[day, m] > 0
            feat[f"{m}_measured"] = int(measured_today)
            if measured_today:
                last_observed_time[m] = day

            if m in last_observed_time:
                feat[f"{m}_hours_since"] = (day - last_observed_time[m]).total_seconds() / 3600
            else:
                feat[f"{m}_hours_since"] = np.nan

            if m in history_ff.columns and len(history_ff) >= 2:
                yest = day - pd.Timedelta(days=1)
                if yest in history_ff.index:
                    prev_val = history_ff.loc[yest, m]
                    feat[f"{m}_delta_1d"] = (cur_val - prev_val
                                             if pd.notna(cur_val) and pd.notna(prev_val) else np.nan)
                else:
                    feat[f"{m}_delta_1d"] = np.nan
            else:
                feat[f"{m}_delta_1d"] = np.nan

            ws = day - pd.Timedelta(days=ROLLING_WINDOW - 1)
            if m in history_ff.columns:
                win = history_ff.loc[(history_ff.index >= ws) & (history_ff.index <= day), m].dropna()
                feat[f"{m}_roll{ROLLING_WINDOW}_min"] = win.min() if len(win) else np.nan
                feat[f"{m}_roll{ROLLING_WINDOW}_max"] = win.max() if len(win) else np.nan
                feat[f"{m}_roll{ROLLING_WINDOW}_mean"] = win.mean() if len(win) else np.nan
            else:
                feat[f"{m}_roll{ROLLING_WINDOW}_min"] = np.nan
                feat[f"{m}_roll{ROLLING_WINDOW}_max"] = np.nan
                feat[f"{m}_roll{ROLLING_WINDOW}_mean"] = np.nan

            if m in baseline and pd.notna(cur_val):
                feat[f"{m}_delta_baseline"] = cur_val - baseline[m]
            else:
                feat[f"{m}_delta_baseline"] = np.nan

            feat[f"{m}_snapshot"] = snapshot.get(m, np.nan)

        feat["day"] = day
        feat["icu_day"] = day_idx
        records.append(feat)

    return pd.DataFrame(records)


def _worker(args):
    sid, vid, admit, discharge, age, sex_male, meas, days = args
    df = _build_admission_features(meas, admit, discharge, age, sex_male, days)
    if df.empty:
        return df
    df["subject_id"] = sid
    df["visit_id"] = vid
    return df


# ---------------------------------------------------------------------------
# eICU-extra: SOFA-trajectory + context features (vectorised, per visit-day)
# ---------------------------------------------------------------------------

def _sofa_trajectory_features(traj: pd.DataFrame) -> pd.DataFrame:
    """Per (visit_id, icu_day): current/prev/delta/running-max subscore per
    organ + total + organ-dysfunction count.  Uses only days <= t (the row's
    own day), so no leakage."""
    w = traj.pivot_table(index=["visit_id", "icu_day"], columns="organ",
                         values="sofa_subscore", aggfunc="first").reset_index()
    w = w.sort_values(["visit_id", "icu_day"])
    out = w[["visit_id", "icu_day"]].copy()
    organs = [o for o in C.ORGAN_SYSTEMS if o in w.columns]
    total = np.zeros(len(w))
    dysf = np.zeros(len(w))
    for o in organs:
        cur = w[o]
        grp = w.groupby("visit_id")[o]
        out[f"sofa_{o}_today"] = cur.values
        out[f"sofa_{o}_prev"] = grp.shift(1).values
        out[f"sofa_{o}_delta"] = (cur - grp.shift(1)).values
        out[f"sofa_{o}_max_so_far"] = grp.cummax().values
        total += cur.fillna(0).values
        dysf += (cur.fillna(0) >= C.DYSFUNCTION_THRESHOLD).astype(int).values
    out["sofa_total_today"] = total
    out["n_organs_dysf_today"] = dysf
    return out


def _context_features(visits, vaso, vent_days, context_daily) -> pd.DataFrame:
    """Per (visit_id, icu_day): n_infusions, mech_vent, vaso_active + per-agent."""
    base = context_daily.rename(columns={}).copy() if len(context_daily) else \
        pd.DataFrame(columns=["visit_id", "icu_day", "n_infusions"])

    if len(vaso):
        v = vaso.copy()
        v["icu_day"] = ((v["time"] - v["visit_id"].map(visits)) / np.timedelta64(1, "D")).astype("int64")
        any_active = v.groupby(["visit_id", "icu_day"]).size().reset_index(name="vaso_active")
        any_active["vaso_active"] = 1
        base = base.merge(any_active, on=["visit_id", "icu_day"], how="outer")
        # explicit per-agent flags (names match C.CARDIO_LEAKAGE_FEATURES)
        for drug, short in [("norepinephrine", "vaso_norepi"), ("epinephrine", "vaso_epi"),
                            ("dopamine", "vaso_dopamine"), ("dobutamine", "vaso_dobutamine"),
                            ("vasopressin", "vaso_vasopressin"), ("phenylephrine", "vaso_phenylephrine")]:
            d = v[v["drug"] == drug].groupby(["visit_id", "icu_day"]).size().reset_index(name=short)
            d[short] = 1
            base = base.merge(d, on=["visit_id", "icu_day"], how="outer")

    if len(vent_days):
        vd = vent_days.copy()
        vd["mech_vent"] = 1
        base = base.merge(vd, on=["visit_id", "icu_day"], how="outer")

    base = base.drop_duplicates(["visit_id", "icu_day"])
    fill0 = [c for c in base.columns if c not in ("visit_id", "icu_day")]
    base[fill0] = base[fill0].fillna(0)
    return base


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------

def build_features(shard_dir, K, admissions, static, labels_long, traj,
                   vasopressors, vent_days, context_daily, out_path, n_jobs=-1):
    import eicu_shard
    import pyarrow as pa
    import pyarrow.parquet as pq

    # label days per visit (any-organ at-risk days)
    days_by = (labels_long.groupby("visit_id")["day"]
               .apply(lambda s: sorted(s.unique())).to_dict())
    static_i = static.set_index("visit_id")
    age_of = static_i["age"]
    sex_of = static_i["sex_male"]

    # global small extras (visit-day / visit grain), merged per shard
    sofa_feat = _sofa_trajectory_features(traj)
    visits_admit = static.set_index("visit_id")["admit_time"]
    ctx = _context_features(visits_admit, vasopressors, vent_days, context_daily)
    ctx_cols = [c for c in ctx.columns if c not in ("visit_id", "icu_day")]
    enc = static[["visit_id", "ethnicity", "unittype", "unitadmitsource"]].copy()
    for col in ["ethnicity", "unittype", "unitadmitsource"]:
        enc[f"{col}_enc"] = enc[col].astype("category").cat.codes
    enc = enc[["visit_id", "ethnicity_enc", "unittype_enc", "unitadmitsource_enc"]]

    adm = admissions[admissions["visit_id"].isin(days_by)].copy()
    adm_shard = adm["visit_id"].to_numpy() % K

    # Stream each shard's features straight to parquet -- never hold the full
    # matrix in memory (the per-organ replicated 2M-row matrix is built lazily
    # at train time).
    writer = None
    col_order = None
    n_rows = 0
    miss_sum = None
    for i in range(K):
        meas_i = pd.read_parquet(eicu_shard.shard_path(shard_dir, i))
        meas_by = dict(tuple(meas_i.groupby("visit_id")))
        bat = adm[adm_shard == i]
        work = []
        for r in bat.itertuples(index=False):
            vid = r.visit_id
            a = age_of.get(vid, np.nan)
            work.append((r.subject_id, vid, r.admit_time, r.discharge_time,
                         float(a) if pd.notna(a) else np.nan,
                         int(sex_of.get(vid, 0)),
                         meas_by.get(vid, _EMPTY_MEAS), days_by[vid]))
        parts = Parallel(n_jobs=n_jobs, batch_size=200)(
            delayed(_worker)(w) for w in work)
        sp = [p for p in parts if not p.empty]
        del meas_i, meas_by, work, parts
        if not sp:
            print(f"    feature shard {i + 1}/{K} (0 rows)", flush=True)
            continue
        f = pd.concat(sp, ignore_index=True)
        del sp
        f = f.merge(sofa_feat, on=["visit_id", "icu_day"], how="left")
        f = f.merge(ctx, on=["visit_id", "icu_day"], how="left")
        f[ctx_cols] = f[ctx_cols].fillna(0)
        f = f.merge(enc, on="visit_id", how="left")
        f64 = f.select_dtypes("float64").columns
        f[f64] = f[f64].astype("float32")
        if col_order is None:
            col_order = list(f.columns)
        f = f[col_order]

        fcols = get_feature_columns(f)
        if miss_sum is None:
            miss_sum = f[fcols].isna().sum()
        else:
            miss_sum = miss_sum.add(f[fcols].isna().sum(), fill_value=0)
        n_rows += len(f)

        tbl = pa.Table.from_pandas(f, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out_path, tbl.schema)
        writer.write_table(tbl)
        print(f"    feature shard {i + 1}/{K} ({len(bat):,} stays, "
              f"{len(f):,} visit-days)", flush=True)
        del f, tbl
    if writer is not None:
        writer.close()
    return {"n_rows": n_rows, "feature_cols": get_feature_columns_from_order(col_order),
            "miss_pct": (miss_sum / max(n_rows, 1) * 100) if miss_sum is not None else None}


def get_feature_columns_from_order(col_order):
    if col_order is None:
        return []
    cols = [c for c in col_order if c not in ID_LABEL_COLS]
    return [c for c in cols if c not in ("ethnicity", "unittype",
                                         "unitadmitsource", "hospitalid")]


def get_feature_columns(merged: pd.DataFrame, organ: str | None = None) -> list[str]:
    cols = [c for c in merged.columns if c not in ID_LABEL_COLS]
    # never feed raw categorical strings or the site id to the model
    cols = [c for c in cols if c not in ("ethnicity", "unittype", "unitadmitsource",
                                         "hospitalid")]
    if organ == "cardio":
        cols = [c for c in cols if c not in C.CARDIO_LEAKAGE_FEATURES]
    return cols


_EMPTY_MEAS = pd.DataFrame(columns=["visit_id", "time", "measure", "value"])


# ---------------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------------

def main(n_jobs=-1):
    import os
    import time
    TIDY = C.PATHS.tidy_dir
    OUT = C.PATHS.out_dir

    def log(m):
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

    import eicu_shard
    t0 = time.time()
    adm = pd.read_parquet(os.path.join(TIDY, "admissions.parquet"))
    static = pd.read_parquet(os.path.join(TIDY, "static.parquet"))
    vaso = pd.read_parquet(os.path.join(TIDY, "vasopressors.parquet"))
    vent = pd.read_parquet(os.path.join(TIDY, "vent_days.parquet"))
    ctx = pd.read_parquet(os.path.join(TIDY, "context_daily.parquet"))
    traj = pd.read_parquet(os.path.join(OUT, "eicu_sofa_long.parquet"))
    labels_long = pd.read_parquet(os.path.join(OUT, "eicu_labels_long.parquet"))
    log(f"Building features for {labels_long['visit_id'].nunique():,} stays, "
        f"{len(labels_long):,} at-risk organ-days ...")

    # reuse the measurement shards written by eicu_extract_sofa; stream features
    # straight to parquet at (visit, day) grain (no per-organ replication).
    K = len([f for f in os.listdir(TIDY) if f.startswith("meas_shard_")])
    out_path = os.path.join(OUT, "eicu_features.parquet")
    info = build_features(TIDY, K, adm, static, labels_long, traj, vaso, vent, ctx,
                          out_path, n_jobs=n_jobs)

    feat_cols = info["feature_cols"]
    log(f"Feature matrix (visit-day grain): {info['n_rows']:,} rows x "
        f"{len(feat_cols)} features")
    shared = [c for c in feat_cols if not c.startswith("gcs_")
              and not c.startswith("sofa_") and not c.startswith("vaso_")
              and c not in ("n_infusions", "mech_vent", "n_organs_dysf_today",
                            "ethnicity_enc", "unittype_enc", "unitadmitsource_enc")]
    log(f"  EHRSHOT-shared feature columns: {len(shared)} (target 184)")

    if info["miss_pct"] is not None:
        miss = info["miss_pct"].sort_values(ascending=False)
        print("\n  Top-20 most-missing features (% NaN):")
        for name, pct in miss.head(20).items():
            print(f"    {name:<28s} {pct:5.1f}%")

    leaked = [c for c in C.CARDIO_LEAKAGE_FEATURES if c in feat_cols]
    log(f"  Cardio leakage check: {len(leaked)} vaso features present in shared set "
        f"(excluded at train time for cardio)")
    log(f"DONE in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
