"""Bag-of-codes baseline: count-vectorized codes known BEFORE the prediction time + logistic regression.

Codes = ICD-10 diagnoses (full code + 3-char category; problem-list at admission, billing codes of
PRIOR hospitalizations), drug names (DRUG//), ventilation modes / mech-vent flags (VENT//) and ICU
unit types — i.e. every categorical token of the harmonized MEDS stream with time <= prediction_time.
No numeric measurements (those are what the FMs/PRISM see).  Features: log1p(count) per code,
vocabulary = codes seen >= 20 times in MGB.  Head: liblinear L2 logistic regression (C=1).
Output: features/bag_of_codes/<site>.npz + preds/bag_of_codes/<site>.parquet.
"""
from __future__ import annotations
import numpy as np
import polars as pl
import scipy.sparse as sp
from common import BENCH_ROOT
from probe_eval import load_grid, run_model

MIN_COUNT = 20


def code_events(site: str) -> pl.LazyFrame:
    hd = BENCH_ROOT / "harmonized" / site
    dx = pl.scan_parquet(hd / "diagnoses.parquet").select("subject_id", "time", code=pl.lit("ICD//") + pl.col("icd10"))
    dx3 = pl.scan_parquet(hd / "diagnoses.parquet").select("subject_id", "time", code=pl.lit("ICD3//") + pl.col("icd10").str.slice(0, 3))
    med = pl.scan_parquet(hd / "medications.parquet").select("subject_id", "time", code=pl.lit("DRUG//") + pl.col("drug"))
    vt = pl.scan_parquet(hd / "ventilation.parquet").filter(pl.col("concept").is_in(["vent_mode", "mech_vent_flag"])).select(
        "subject_id", "time", code=pl.when(pl.col("concept") == "vent_mode").then(pl.lit("VENT//MODE//") + pl.col("text")).otherwise(pl.lit("VENT//MECH//") + pl.col("value").cast(pl.Int64).cast(pl.String)))
    icu = pl.scan_parquet(hd / "icustays.parquet").select("subject_id", time=pl.col("intime"), code=pl.lit("ICU//") + pl.col("unit_type").fill_null("ICU"))
    return pl.concat([dx, dx3, med, vt, icu]).filter(pl.col("code").is_not_null())


def counts(site: str, vocab: dict[str, int] | None):
    grid = load_grid(site).with_row_index("row").with_columns(pl.col("row").cast(pl.Int64))
    ev = code_events(site)
    # dedupe identical (subject, time, code) to avoid hourly-repeated infusion rows dominating
    ev = ev.unique(["subject_id", "time", "code"])
    j = (grid.lazy().select("row", "subject_id", "prediction_time").join(ev, on="subject_id")
         .filter(pl.col("time") <= pl.col("prediction_time")).group_by("row", "code").len().collect(engine="streaming"))
    if vocab is None:
        vc = j.group_by("code").agg(pl.col("len").sum()).filter(pl.col("len") >= MIN_COUNT).sort("code")
        vocab = {c: i for i, c in enumerate(vc["code"].to_list())}
    j = j.with_columns(col=pl.col("code").replace_strict(vocab, default=None, return_dtype=pl.Int64)).drop_nulls("col")
    X = sp.csr_matrix((np.log1p(j["len"].to_numpy().astype(np.float32)), (j["row"].to_numpy(), j["col"].to_numpy())), shape=(grid.height, len(vocab)))
    print(f"[{site}] bag-of-codes: {X.shape}, nnz={X.nnz}, rows with >=1 code: {(X.getnnz(axis=1) > 0).mean():.3f}")
    return X, vocab


def main(sites=("mgb", "mimic", "eicu")):
    out = BENCH_ROOT / "features" / "bag_of_codes"; out.mkdir(parents=True, exist_ok=True)
    X, vocab = counts("mgb", None); feats = {"mgb": X}; sp.save_npz(out / "mgb.npz", X)
    for s in sites[1:]:
        if (BENCH_ROOT / "labels" / s / "labels_wide.parquet").exists():
            feats[s], _ = counts(s, vocab); sp.save_npz(out / f"{s}.npz", feats[s])
    run_model("bag_of_codes", feats, sites=list(feats))


if __name__ == "__main__":
    main()
