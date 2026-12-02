#!/usr/bin/env python
"""Harmonized tables -> Delphi-2M .bin trajectories (mirrors pipeline_delphi/mimic_to_delphi.py).

Delphi consumes (patient_id, age_days, token) uint32 triples, age-ordered per patient. Events are
ICD-10 diagnoses rolled up to 3 chars ("ICD10:XXX"), timed at the harmonized diagnosis time
(problem list -> first ICU admission, billing -> hospital discharge), plus the sex token first and
a Death token at death_time.  age_days = age at first ICU intime (years*365.25) + days since.
Stores (model_token_id - 1) in the .bin exactly like mimic_to_delphi.py (Delphi adds 1 in get_batch).
Output: <out_dir>/{train.bin,val.bin,labels.csv,meta.txt,vocab.json}
Run: conda run -n delphi python tables_to_delphi.py <site> <out_dir> [--vocab <mgb_out_dir>/vocab.json]
     (external sites reuse the MGB vocab so the trained model can embed them)
"""
from __future__ import annotations
import argparse, json
import numpy as np
import pandas as pd
import polars as pl
from common import BENCH_ROOT

DAYS_PER_YEAR = 365.25
TOK_FEMALE, TOK_MALE, FIRST_EVENT_TOKEN = 2, 3, 4
MAX_AGE_DAYS = int(120 * DAYS_PER_YEAR)


def build_events(site: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    hd = BENCH_ROOT / "harmonized" / site
    pt = pl.read_parquet(hd / "patients.parquet"); icu = pl.read_parquet(hd / "icustays.parquet")
    first_in = icu.group_by("subject_id").agg(pl.col("intime").min().alias("first_intime"), pl.col("death_time").min().alias("death_time"))
    pt = pt.join(first_in, on="subject_id", how="inner")
    dx = pl.read_parquet(hd / "diagnoses.parquet").with_columns(event_code=pl.lit("ICD10:") + pl.col("icd10").str.slice(0, 3)).select("subject_id", "time", "event_code")
    dx = dx.join(pt.select("subject_id", "age", "first_intime"), on="subject_id")
    dx = dx.with_columns(age_days=pl.col("age").fill_null(60.0) * DAYS_PER_YEAR + (pl.col("time") - pl.col("first_intime")).dt.total_seconds() / 86400.0)
    return pt, dx.select("subject_id", "age_days", "event_code")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("site"); ap.add_argument("out_dir"); ap.add_argument("--vocab", default=None)
    ap.add_argument("--val_frac", type=float, default=0.1); ap.add_argument("--min_code_count", type=int, default=10); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    from pathlib import Path
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    pt, dx = build_events(a.site)
    if a.vocab:
        code2tok = json.load(open(a.vocab)); code2tok = {k: int(v) for k, v in code2tok.items()}
        death_tok = code2tok.pop("__DEATH__"); vocab_size = max(list(code2tok.values()) + [death_tok]) + 1
        dx = dx.filter(pl.col("event_code").is_in(list(code2tok)))
    else:
        vc = dx.group_by("event_code").len().filter(pl.col("len") >= a.min_code_count)
        codes = sorted(vc["event_code"].to_list()); code2tok = {c: i for i, c in enumerate(codes, start=FIRST_EVENT_TOKEN)}
        death_tok = FIRST_EVENT_TOKEN + len(codes); vocab_size = death_tok + 1
        dx = dx.filter(pl.col("event_code").is_in(codes))
        json.dump({**code2tok, "__DEATH__": death_tok}, open(out / "vocab.json", "w"))
    dx = dx.with_columns(token_id=pl.col("event_code").replace_strict(code2tok, return_dtype=pl.Int64))
    # sex token at min age; death token
    min_age = dx.group_by("subject_id").agg(pl.col("age_days").min().alias("age_days"))
    sex = min_age.join(pt.select("subject_id", "sex"), on="subject_id").with_columns(token_id=pl.when(pl.col("sex") == "F").then(TOK_FEMALE).otherwise(TOK_MALE).cast(pl.Int64)).select("subject_id", "age_days", "token_id")
    death = (pt.filter(pl.col("death_time").is_not_null()).with_columns(age_days=pl.col("age").fill_null(60.0) * DAYS_PER_YEAR + (pl.col("death_time") - pl.col("first_intime")).dt.total_seconds() / 86400.0, token_id=pl.lit(death_tok).cast(pl.Int64))
             .filter(pl.col("subject_id").is_in(min_age["subject_id"])).select("subject_id", "age_days", "token_id"))
    arr = pl.concat([sex, dx.select("subject_id", "age_days", "token_id"), death]).drop_nulls().sort("subject_id", "age_days")
    sids = arr["subject_id"].unique().sort(); sid2pid = {int(s): i for i, s in enumerate(sids.to_list(), start=1)}
    arr = arr.with_columns(patient_id=pl.col("subject_id").replace_strict(sid2pid, return_dtype=pl.Int64))
    pl.DataFrame({"subject_id": sids, "patient_id": list(range(1, len(sids) + 1))}).write_parquet(out / "patient_map.parquet")
    age_u32 = np.rint(arr["age_days"].to_numpy()).clip(0, MAX_AGE_DAYS).astype(np.uint32)
    tok = (arr["token_id"].to_numpy() - 1); assert tok.min() >= 1 and tok.max() + 1 < vocab_size
    pid = arr["patient_id"].to_numpy().astype(np.uint32)
    rng = np.random.default_rng(a.seed); perm = rng.permutation(np.arange(1, len(sids) + 1)); val = set(perm[: int(len(sids) * a.val_frac)].tolist())
    is_val = np.isin(pid, list(val))
    trip = np.stack([pid, age_u32, tok.astype(np.uint32)], axis=1).astype(np.uint32)
    trip[~is_val].tofile(out / "train.bin"); trip[is_val].tofile(out / "val.bin")
    labels = [(0, "Padding"), (1, "No event"), (TOK_FEMALE, "Female"), (TOK_MALE, "Male")] + [(t, c) for c, t in sorted(code2tok.items(), key=lambda kv: kv[1])] + [(death_tok, "Death")]
    pd.DataFrame(labels, columns=["index", "name"]).to_csv(out / "labels.csv", index=False)
    open(out / "meta.txt", "w").write(f"vocab_size={vocab_size}\nn_patients={len(sids)}\nn_train_rows={int((~is_val).sum())}\nn_val_rows={int(is_val.sum())}\nicd_rollup_3char=True\nmin_code_count={a.min_code_count}\n")
    print(f"[{a.site}] vocab_size={vocab_size} patients={len(sids)} rows={len(trip)} -> {out}")


if __name__ == "__main__":
    main()
