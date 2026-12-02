"""Adapter contract for the baseline-FM eval framework.

Every model is scored on the SAME tasks via one of two adapter modes:

  * "linear_probe"  -- extract a frozen patient representation at each label's
                       prediction_time, fit logistic regression on the train split,
                       predict scores on the held-out split. Works for any model that
                       can emit an embedding (CEHR-BERT, CORE-BEHRT, EHRMamba, MOTOR,
                       CLMBR, frozen CEHR-GPT/ESGPT, ...).
  * "zero_shot"     -- the model emits a probability directly (generative models that
                       can compute P(outcome | history): ETHOS, CEHR-GPT, MOTOR, ...).

An adapter consumes a task's label DataFrame (subject_id, prediction_time,
boolean_value, split) and writes predictions parquet:
    subject_id, prediction_time, predicted_score
to  eval/predictions/<model>/<task>.parquet  (held-out rows).

This file defines the interface + a generic linear-probe helper so each concrete
adapter only has to implement `embed(subject_id, prediction_time) -> np.ndarray`.
"""
from __future__ import annotations

import abc
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class ModelAdapter(abc.ABC):
    name: str = "base"
    mode: str = "linear_probe"  # or "zero_shot"

    @abc.abstractmethod
    def predict_task(self, labels: pl.DataFrame) -> pl.DataFrame:
        """Return predictions (subject_id, prediction_time, predicted_score) for held-out rows."""

    def run(self, labels: pl.DataFrame, out_path: str | Path) -> Path:
        preds = self.predict_task(labels)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        preds.select(["subject_id", "prediction_time", "predicted_score"]).write_parquet(out_path)
        return out_path


class LinearProbeAdapter(ModelAdapter):
    """Frozen-feature linear probe: subclasses implement `embed_batch`.

    embed_batch(rows: pl.DataFrame) -> np.ndarray of shape (len(rows), D)
    where rows has columns subject_id, prediction_time. The model is frozen; only the
    logistic-regression head is fit (on the train split) and applied to held-out.
    """
    mode = "linear_probe"

    @abc.abstractmethod
    def embed_batch(self, rows: pl.DataFrame) -> np.ndarray: ...

    def predict_task(self, labels: pl.DataFrame) -> pl.DataFrame:
        train = labels.filter(pl.col("split") == "train")
        test = labels.filter(pl.col("split") == "held_out")
        if test.height == 0:                     # some cohorts use "test" naming
            test = labels.filter(pl.col("split") == "test")
        Xtr = self.embed_batch(train)
        Xte = self.embed_batch(test)
        ytr = train["boolean_value"].to_numpy().astype(int)
        scaler = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(scaler.transform(Xtr), ytr)
        scores = clf.predict_proba(scaler.transform(Xte))[:, 1]
        return test.select(["subject_id", "prediction_time"]).with_columns(
            pl.Series("predicted_score", scores)
        )
