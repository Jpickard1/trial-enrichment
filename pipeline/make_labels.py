#!/usr/bin/env python
"""Organ-failure onset labels on the 6h grid + GroupKFold(5) folds + the shared sampled grid.

Task definition (PRISM-style new-onset, applied on the 6h grid; identical for all sites):
  For organ o and grid point k (time t_k) of an ICU stay:
    at_risk(o,k)  = sofa_o(k) is not null AND sofa_o(k) < 2 AND grid point k+1 exists in the stay
                    respiratory only: AND resp_carry_max(k) is not >= 2, where resp_carry_max is the
                    largest respiratory score the windows of s_{k+1..k+3} would get from data at or
                    before t_k alone (sofa6h.py).  Without it a row could be labelled positive by the
                    PaO2 -> SpO2 fallback switching on as an old PaO2 ages out, with no new data.
    y_6h(o,k)     = 1[ sofa_o(k+1) >= 2 ]                 (null if sofa_o(k+1) is null)
    y_24h(o,k)    = 1[ max_{j=1..4, k+j in stay} sofa_o(k+j) >= 2 ]  (null if all are null;
                    stays ending before t_k+24h are censored-negative on the unobserved part)
  12 tasks = 6 organs x {6h, 24h}.  Labels are stored wide: y_<organ>_<h>h (null = not in task).

Folds: sklearn GroupKFold(n_splits=5) over subject_id on the label table ordered by subject_id
(deterministic, no shuffle) — the PRISM convention.  fold in 0..4 (the held-out fold of the row).

Shared sampled grid: to bound embedding cost every model (PRISM, bag-of-codes, MEDS-Tab, FMs) is
trained / evaluated on the SAME rows: whole subjects are drawn (seed 42) until the number of grid
points that belong to >=1 task reaches GRID_CAP[site].  `sampled` marks those rows.

A fixed subject list can be used instead of a fresh draw: with SAMPLE_SUBJECTS_DIR set, `sampled`
marks the rows of the subjects listed in <dir>/<site>.parquet (column subject_id) and no draw is
made.  This is how the benchmark subset of an earlier grid is carried onto regenerated labels, so
that stored foundation-model embeddings keep pointing at the same patients
(restore_benchmark_sample.py writes the lists).

Run: conda run -n medstab python make_labels.py <site>
Out: BENCH_ROOT/labels/<site>/labels_wide.parquet
"""
from __future__ import annotations
import os
import sys
import numpy as np
import polars as pl
from sklearn.model_selection import GroupKFold
from common import BENCH_ROOT, site_dir, ORGANS, HORIZONS_H, GRID_STEP_H, DYSFUNCTION_THRESHOLD, N_FOLDS, SEED

GRID_CAP = {"mgb": 120_000, "mimic": 60_000, "eicu": 60_000}
THR = DYSFUNCTION_THRESHOLD

# Censoring of a horizon window that runs past the end of the stay.
#   "negative" (default) : score the observed part; an unobserved tail counts as no event.
#   "observed"           : keep a no-event row only when the full window is inside the stay.
# "negative" is the default because it is what the published 6h and 24h labels used, so the
# extension to 12 horizons leaves every existing number intact and no probe needs refitting.
# It does let discharge timing leak into the long horizons, which is why "observed" exists as a
# sensitivity arm.  At 6h the two rules coincide, since at_risk already requires bin k+1.
# Frozen: the horizons whose at-risk union defines which grid rows exist at all.
GRID_TASKS_H = [6, 24]

CENSOR = os.environ.get("LABEL_CENSOR", "negative")
assert CENSOR in ("negative", "observed"), f"LABEL_CENSOR must be negative|observed, got {CENSOR!r}"
SUFFIX = "" if CENSOR == "negative" else "_obscens"
SAMPLE_SUBJECTS_DIR = os.environ.get("SAMPLE_SUBJECTS_DIR", "")


def main(site: str):
    s = pl.read_parquet(BENCH_ROOT / "sofa" / site / "sofa6h.parquet").sort("stay_id", "k")
    assert "resp_carry_max" in s.columns, "sofa6h.parquet predates the respiratory carry-over column; rerun sofa6h.py"
    kmax = s.group_by("stay_id").agg(pl.col("k").max().alias("kmax"))
    s = s.join(kmax, on="stay_id")
    cols = []
    nbins_max = max(HORIZONS_H) // GRID_STEP_H
    for o in ORGANS:
        c = pl.col(f"sofa_{o}")
        nxt = [c.shift(-j).over("stay_id") for j in range(1, nbins_max + 1)]
        at_risk = c.is_not_null() & (c < THR) & (pl.col("k") + 1 <= pl.col("kmax"))
        if o == "resp":
            # a null carry score (no PaO2 / SpO2 in any partial window) implies nothing, so it stays
            at_risk = at_risk & ~(pl.col("resp_carry_max") >= THR).fill_null(False)
        for h in HORIZONS_H:
            nb = h // GRID_STEP_H
            fut = pl.max_horizontal(nxt[:nb])
            if CENSOR == "negative":
                y = pl.when(at_risk & fut.is_not_null()).then((fut >= THR).cast(pl.Int8)).otherwise(None)
            else:
                # "observed": a no-event row is kept only when the whole window is inside the stay,
                # so a short stay cannot contribute a negative it was never observed long enough to earn.
                event = fut.is_not_null() & (fut >= THR)
                full = (pl.col("k") + nb) <= pl.col("kmax")
                y = (pl.when(at_risk & event).then(pl.lit(1, pl.Int8))
                       .when(at_risk & full).then(pl.lit(0, pl.Int8))
                       .otherwise(None))
            cols.append(y.alias(f"y_{o}_{h}h"))
    lab = s.with_columns(cols)
    ycols = [f"y_{o}_{h}h" for o in ORGANS for h in HORIZONS_H]
    # Row membership and the sampled draw are defined by GRID_TASKS_H only, NOT by HORIZONS_H.
    # A longer horizon is non-null on a superset of rows (it maxes over more future bins), so
    # deriving membership from all 12 would admit new rows, shift the seed-42 draw, and break
    # row alignment with the stored FM embeddings and features/prism/<site>.parquet.  The shared
    # grid is the one thing every model in the benchmark has in common; it stays frozen.
    gridcols = [f"y_{o}_{h}h" for o in ORGANS for h in GRID_TASKS_H]
    lab = lab.with_columns(in_any_task=pl.any_horizontal([pl.col(c).is_not_null() for c in gridcols]))
    lab = lab.filter(pl.col("in_any_task")).sort("subject_id", "stay_id", "k")
    # ---- folds (GroupKFold by subject, deterministic)
    groups = lab["subject_id"].to_numpy()
    fold = np.full(len(groups), -1, dtype=np.int8)
    for i, (_, te) in enumerate(GroupKFold(n_splits=N_FOLDS).split(np.zeros(len(groups)), groups=groups)):
        fold[te] = i
    lab = lab.with_columns(fold=pl.Series(fold))
    # ---- shared sampled grid (whole subjects)
    subj = lab["subject_id"].unique().sort().to_numpy()
    if SAMPLE_SUBJECTS_DIR:
        want = set(pl.read_parquet(os.path.join(SAMPLE_SUBJECTS_DIR, f"{site}.parquet"))["subject_id"].to_list())
        chosen = want & set(subj.tolist())
        print(f"[{site}] fixed subject list: {len(want)} listed, {len(chosen)} have label rows on this grid")
    else:
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(subj)
        n_per = lab.group_by("subject_id").len()
        n_map = dict(zip(n_per["subject_id"].to_list(), n_per["len"].to_list()))
        cum, chosen = 0, []
        for sid in perm:
            if cum >= GRID_CAP[site]:
                break
            chosen.append(int(sid)); cum += n_map[int(sid)]
        chosen = set(chosen)
    lab = lab.with_columns(sampled=pl.col("subject_id").is_in(list(chosen)))
    lab = lab.rename({"t": "prediction_time"})
    keep = ["subject_id", "stay_id", "k", "prediction_time", "fold", "sampled"] + ycols + [f"sofa_{o}" for o in ORGANS] + ["sofa_total", "n_comp"]
    out = site_dir("labels", site) / f"labels_wide{SUFFIX}.parquet"
    lab.select(keep).write_parquet(out)
    print(f"[{site}] rows={lab.height} subjects={len(subj)} sampled_rows={lab['sampled'].sum()} sampled_subjects={len(chosen)}")
    summ = lab.select([pl.col(c).is_not_null().sum().alias(c + "_n") for c in ycols] + [pl.col(c).mean().alias(c + "_rate") for c in ycols]).to_dicts()[0]
    for c in ycols:
        print(f"  {c:18s} n={summ[c+'_n']:8d} rate={summ[c+'_rate']:.4f}")
    print(lab.group_by("fold").len().sort("fold"))


if __name__ == "__main__":
    main(sys.argv[1])
