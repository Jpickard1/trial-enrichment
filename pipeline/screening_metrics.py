#!/usr/bin/env python
"""Stay-level screening metrics shared by Fig. 4 and its multi-horizon companion.

The enrollment definitions are those of enrichment_framec.stay_table / summarise, which Fig. 4
(fig_enrichment_tradeoff_framec.py) uses for every point it draws:

  rows         the at-risk rows of one organ-horizon task, i.e. rows whose label y_<o>_<h>h is
               non-null (make_labels.py: s_o(t_k) observed and < 2, k < K_i, the respiratory
               carry-over exclusion, and at least one observed score in the window)
  enrollment   each stay is enrolled at its FIRST at-risk row (in k) whose flag is set; for a
               PRISM threshold c the flag is p >= c on the calibrated score
  TP           the label at that enrolling row is 1
  PPV          TP / stays enrolled
  sensitivity  TP / stays with any positive at-risk row
  random PPV   mean over stays of the within-stay positive rate: the exact expectation of
               enrolling every stay at a uniformly random at-risk row

stay_table() builds a per-stay frame for one flag, which costs a groupby per threshold.
enrollment_counts() computes the same four counts from a task sorted once, so a sweep over
hundreds of thresholds and a dozen horizons stays cheap; test_screening_metrics.py checks the two
agree on the real 24 h tasks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from enrichment_framec import THRESHOLDS, calibrate
from enrichment_framec_v2 import match, prism_curve

MIN_ENROLLED = 20          # PPV on a handful of stays is noise
N_CURVE_QUANTILES = 81     # candidate thresholds per curve, on top of THRESHOLDS
TASK_COLUMNS = ("stay_id", "k", "fold")


def _require(df: pd.DataFrame, cols: Sequence[str], what: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{what}: missing column(s) {missing}")


def task_rows(d: pd.DataFrame, organ: str, horizon: int) -> pd.DataFrame:
    """At-risk rows of one organ-horizon task, with its label renamed to ``y``.

    Args:
        d: Grid rows as returned by enrichment_framec.load (any number of horizons).
        organ: Organ key, e.g. ``"renal"``.
        horizon: Horizon in hours.

    Returns:
        A copy of the at-risk rows, ``y`` cast to int; the score stays in ``p_<organ>_<h>h``.

    Raises:
        ValueError: If the horizon's columns or a key column are absent, no row is at risk, or
            an at-risk row has no score.
    """
    y_col, p_col = f"y_{organ}_{horizon}h", f"p_{organ}_{horizon}h"
    absent = [c for c in (y_col, p_col) if c not in d.columns]
    if absent:
        raise ValueError(f"horizon {horizon}h for organ {organ!r} is absent from the data (no {absent})")
    _require(d, TASK_COLUMNS, f"task {organ}/{horizon}h")
    at_risk = d[y_col].notna()
    if not at_risk.any():
        raise ValueError(f"task {organ}/{horizon}h has no at-risk rows")
    # Fig. 4 used to drop unscored rows silently; an at-risk row without a score would bias every
    # stay-level rate, so it is an error rather than a filter.
    n_nan = int(d.loc[at_risk, p_col].isna().sum())
    if n_nan:
        raise ValueError(f"task {organ}/{horizon}h: {n_nan} at-risk rows have a NaN probability")
    sub = d[at_risk].copy().rename(columns={y_col: "y"})
    sub["y"] = sub["y"].astype(int)
    return sub


def calibrated_score(sub: pd.DataFrame, organ: str, horizon: int) -> np.ndarray:
    """Cross-fitted isotonic probability for each row of ``task_rows(d, organ, horizon)``."""
    return calibrate(sub[f"p_{organ}_{horizon}h"].to_numpy(float), sub["y"].to_numpy(), sub["fold"].to_numpy())


def curve_thresholds(p: np.ndarray) -> np.ndarray:
    """Candidate thresholds for a swept curve: score quantiles plus the fixed THRESHOLDS."""
    return np.unique(np.concatenate([np.quantile(p, np.linspace(0, 1, N_CURVE_QUANTILES)), THRESHOLDS]))


def random_time_ppv(sub: pd.DataFrame) -> float:
    """Expected PPV of enrolling every stay at a uniformly random at-risk row."""
    return float(sub.groupby("stay_id")["y"].mean().mean())


def sofa_rule_flag(sub: pd.DataFrame) -> np.ndarray:
    """Total SOFA >= 2 at the row; an unrecorded total does not flag."""
    _require(sub, ["sofa_total"], "SOFA rule")
    return sub["sofa_total"].fillna(0).to_numpy() >= 2


def rule_flags(sub: pd.DataFrame, organ: str) -> dict[str, np.ndarray]:
    """The comparator rules Fig. 4 marks, keyed by its rule names."""
    _require(sub, ["qsofa", f"sofa_{organ}"], f"comparator rules for {organ}")
    rules = {"SOFA": sofa_rule_flag(sub), "qSOFA": sub["qsofa"].fillna(0).to_numpy() >= 2,
             "subscore": sub[f"sofa_{organ}"].to_numpy() == 1}
    if organ == "renal":
        _require(sub, ["kdigo"], "KDIGO rule")
        rules["KDIGO"] = sub["kdigo"].fillna(False).to_numpy(bool)
    return rules


@dataclass(frozen=True)
class SortedTask:
    """At-risk rows sorted once by (stay, k), so each flag needs no further sort or groupby.

    Attributes:
        order: Permutation taking the task's row order to the sorted order.
        stay: Stay ids, sorted.
        y: Labels in sorted order.
        n_cases: Stays with any positive at-risk row (the sensitivity denominator).
    """

    order: np.ndarray
    stay: np.ndarray
    y: np.ndarray
    n_cases: int

    @classmethod
    def from_rows(cls, sub: pd.DataFrame) -> "SortedTask":
        """Sort the at-risk rows of ``task_rows`` by (stay, k)."""
        _require(sub, ["stay_id", "k", "y"], "sorted task")
        stay, k = sub["stay_id"].to_numpy(), sub["k"].to_numpy()
        order = np.lexsort((k, stay))
        st, kk, yy = stay[order], k[order], sub["y"].to_numpy()[order].astype(np.int64)
        if np.any((st[1:] == st[:-1]) & (kk[1:] == kk[:-1])):
            raise ValueError("duplicate (stay_id, k) rows: the first enrolling row is ambiguous")
        first = np.r_[True, st[1:] != st[:-1]]
        n_cases = int(np.maximum.reduceat(yy, np.flatnonzero(first)).sum()) if len(yy) else 0
        return cls(order=order, stay=st, y=yy, n_cases=n_cases)


def enrollment_counts(task: SortedTask, flag: np.ndarray) -> tuple[int, int]:
    """Stays enrolled and true positives for one flag given in the task's original row order."""
    flag = np.asarray(flag, bool)
    if flag.shape != task.order.shape:
        raise ValueError(f"flag has {flag.size} rows, task has {task.order.size}")
    idx = np.flatnonzero(flag[task.order])
    # Rows are sorted by (stay, k), so the first occurrence of each stay among the flagged rows is
    # that stay's enrolling row.
    _, first = np.unique(task.stay[idx], return_index=True)
    enrol = idx[first]
    return int(enrol.size), int(task.y[enrol].sum())


def operating_point(task: SortedTask, flag: np.ndarray) -> dict[str, float]:
    """PPV and sensitivity of enrolling on ``flag``.

    Returns:
        ``n_enrolled``, ``n_tp``, ``n_cases``, ``ppv`` (NaN if nothing enrolled) and
        ``sensitivity`` (NaN if the task has no case).
    """
    n_enrolled, n_tp = enrollment_counts(task, flag)
    return dict(n_enrolled=n_enrolled, n_tp=n_tp, n_cases=task.n_cases,
                ppv=n_tp / n_enrolled if n_enrolled else np.nan,
                sensitivity=n_tp / task.n_cases if task.n_cases else np.nan)


def threshold_sweep(task: SortedTask, p: np.ndarray, thresholds: Sequence[float],
                    min_enrolled: int = MIN_ENROLLED) -> pd.DataFrame:
    """Operating points of ``p >= c`` for every threshold c, in threshold order.

    Args:
        task: The sorted at-risk rows.
        p: Calibrated probability per row, in the task's original row order.
        thresholds: Candidate thresholds.
        min_enrolled: Operating points enrolling fewer stays are dropped.

    Returns:
        One row per kept threshold: threshold, n_enrolled, n_tp, n_cases, ppv, sensitivity.

    Raises:
        ValueError: If ``p`` contains NaN.
    """
    p = np.asarray(p, float)
    if np.isnan(p).any():
        raise ValueError("NaN probabilities in the threshold sweep")
    rows = [dict(threshold=float(c), **operating_point(task, p >= c)) for c in np.sort(np.asarray(thresholds, float))]
    out = pd.DataFrame(rows, columns=["threshold", "n_enrolled", "n_tp", "n_cases", "ppv", "sensitivity"])
    return out[out["n_enrolled"] >= min_enrolled].reset_index(drop=True)


def sofa_matched_threshold(sub: pd.DataFrame, p: np.ndarray, onset: pd.Series, sofa_sensitivity: float) -> float:
    """PRISM's threshold at the SOFA >= 2 rule's stay-level sensitivity, as Fig. 4's diamond.

    Fig. 4 takes the HIGHEST threshold whose sensitivity reaches the target (enrichment_framec_v2.match
    over the 401-quantile scan of prism_curve), not the most precise of those thresholds; the two
    differ where the curve turns back on itself.

    Args:
        sub: At-risk rows from ``task_rows``.
        p: Calibrated probability per row of ``sub``.
        onset: Per-stay onset grid point (enrichment_framec.onset_k); carried for prism_curve's signature.
        sofa_sensitivity: The rule's stay-level sensitivity.

    Returns:
        The threshold, or NaN when no threshold reaches the target (match() would then fall back
        to PRISM's most sensitive threshold, which is not a matched point).
    """
    if not np.isfinite(sofa_sensitivity):
        return np.nan
    _, thr, attained = match(prism_curve(sub, p, onset), {"recall": sofa_sensitivity, "precision": np.inf})[0]
    return thr if attained else np.nan
