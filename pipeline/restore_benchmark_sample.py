#!/usr/bin/env python
"""Carry the benchmark subject sample of an earlier root onto the regenerated grid, and account for every row.

Step 1 (--write-lists): BENCH_ROOT/benchmark_subjects/<site>.parquet = the subject_ids that were
        `sampled` in <old_root>/labels/<site>/labels_wide.parquet.  make_labels.py is then run
        with SAMPLE_SUBJECTS_DIR pointing there (jobs/restore_benchmark_sample.sh).
Step 2 (--report): compares the old sampled grid with the restored one, row by row on
        (stay_id, k), and checks every stored foundation-model embedding file:
          retained   rows in both grids (a stored embedding of the row is still valid: embeddings
                     depend on the prediction time, not on the label)
          lost       old rows absent from the new grid, by cause
          new        rows of the same subjects that the frozen grid did not contain
        Writes BENCH_ROOT/results/benchmark_restore/{row_accounting,embedding_coverage}.csv and
        BENCH_ROOT/benchmark_subjects/rows_needing_embedding_<site>.parquet: the rows no stored
        embedding file covers (the same list for every model whose file exists; a model whose
        file is missing needs every row).  rows_without_model_input_<site>_<model>.parquet lists
        retained rows the embedder flagged ok = 0 (no input, zero vector): not a re-embedding need.
        embedding_row_map_<site>.parquet maps each restored grid row (new_row, load_grid order) to
        its row in the stored embedding files (old_row; null where there is none).
Run: python restore_benchmark_sample.py --old-root /data/nguyenha/bfm/mgb_bench --write-lists | --report
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from common import BENCH_ROOT, SITES, ORGANS

MODELS = ["ethos", "genhpf", "cehrbert", "cehrgpt", "delphi"]
KEYS = ["stay_id", "k"]


def write_lists(old: Path) -> None:
    out = BENCH_ROOT / "benchmark_subjects"; out.mkdir(parents=True, exist_ok=True)
    for site in SITES:
        s = (pl.read_parquet(old / "labels" / site / "labels_wide.parquet", columns=["subject_id", "sampled"])
               .filter(pl.col("sampled")).select("subject_id").unique().sort("subject_id"))
        s.write_parquet(out / f"{site}.parquet")
        print(f"[{site}] {s.height} benchmark subjects -> {out / (site + '.parquet')}")


def report(old: Path) -> None:
    res = BENCH_ROOT / "results" / "benchmark_restore"; res.mkdir(parents=True, exist_ok=True)
    acc, cov = [], []
    for site in SITES:
        o = pl.read_parquet(old / "labels" / site / "labels_wide.parquet").filter(pl.col("sampled")).sort("subject_id", "stay_id", "k").with_row_index("old_row")
        n = pl.read_parquet(BENCH_ROOT / "labels" / site / "labels_wide.parquet").filter(pl.col("sampled")).sort("subject_id", "stay_id", "k")
        assert set(n["subject_id"].unique()) <= set(o["subject_id"].unique())
        keep = n.join(o.select(KEYS + ["old_row"]), on=KEYS, how="inner")
        new = n.join(o.select(KEYS), on=KEYS, how="anti")
        lost = o.join(n.select(KEYS), on=KEYS, how="anti")
        # ---- why rows were lost
        pts = pl.read_parquet(old / "harmonized" / site / "patients.parquet").select("subject_id", "age")
        lost = lost.join(pts, on="subject_id", how="left")
        minor = lost.filter(pl.col("age") < 18)
        rest = lost.filter(~(pl.col("age") < 18))
        ycols = [c for c in o.columns if c.startswith("y_")]
        any_label = pl.any_horizontal([pl.col(c).is_not_null() for c in ycols])
        non_resp = pl.any_horizontal([pl.col(c).is_not_null() for c in ycols if not c.startswith("y_resp_")])
        s = pl.read_parquet(BENCH_ROOT / "sofa" / site / "sofa6h.parquet", columns=["stay_id", "k", "resp_carry_max"])
        rest = rest.join(s, on=KEYS, how="left")
        relic = rest.filter(~any_label).height                    # frozen-grid rows that carried no label in any task
        resp_only = rest.filter(any_label & ~non_resp)            # in a task only through the respiratory label
        a2 = resp_only.filter(pl.col("resp_carry_max") >= 2).height
        a1 = resp_only.height - a2
        other = rest.filter(non_resp).height
        # respiratory risk-set changes inside retained rows
        rr = keep.select(KEYS + ["y_resp_6h"]).join(o.select(KEYS + [pl.col("y_resp_6h").alias("old_y")]), on=KEYS)
        acc.append(dict(site=site, old_subjects=o["subject_id"].n_unique(), restored_subjects=n["subject_id"].n_unique(),
                        old_rows=o.height, restored_rows=n.height, retained=keep.height, lost=lost.height, new=new.height,
                        lost_under_18=minor.height, lost_subjects_under_18=minor["subject_id"].n_unique(),
                        lost_no_label_in_frozen_grid=relic, lost_resp_only_carry_rule=a2, lost_resp_only_other=a1, lost_other=other,
                        retained_rows_leaving_resp_risk_set=rr.filter(pl.col("old_y").is_not_null() & pl.col("y_resp_6h").is_null()).height,
                        retained_rows_resp_at_risk_old=int(rr["old_y"].is_not_null().sum()), retained_rows_resp_at_risk_new=int(rr["y_resp_6h"].is_not_null().sum())))
        out = BENCH_ROOT / "benchmark_subjects"
        new.select("subject_id", "stay_id", "k", "prediction_time").write_parquet(out / f"rows_needing_embedding_{site}.parquet")
        # position of every restored row in the stored embedding files (old sampled-grid order); null = no stored embedding
        (n.with_row_index("new_row").select("new_row", "subject_id", "stay_id", "k", "prediction_time")
          .join(o.select(KEYS + ["old_row"]), on=KEYS, how="left").sort("new_row")
          .write_parquet(out / f"embedding_row_map_{site}.parquet"))
        old_row = keep["old_row"].to_numpy()
        for m in MODELS:
            f = old / "embeddings" / m / f"{site}.npz"
            d = dict(site=site, model=m, restored_rows=n.height, file=str(f) if f.exists() else "MISSING")
            if f.exists():
                z = np.load(f)
                assert z["X"].shape[0] == o.height, f"{f}: {z['X'].shape[0]} rows, old grid has {o.height}"
                ok = z["ok"].astype(bool) if "ok" in z.files else np.ones(o.height, bool)
                ok &= np.isfinite(z["X"]).all(axis=1)
                # ok = 0 is the embedder's own "no input for this row" flag (zero vector); such a row HAS a
                # stored embedding and re-running the embedder would give the same zero vector.
                d.update(embedding_rows=int(z["X"].shape[0]), with_embedding=keep.height, of_which_no_model_input=int((~ok[old_row]).sum()))
                if (~ok[old_row]).any():
                    keep.filter(pl.Series(~ok[old_row])).select("subject_id", "stay_id", "k", "prediction_time").write_parquet(out / f"rows_without_model_input_{site}_{m}.parquet")
            else:
                d.update(embedding_rows=0, with_embedding=0, of_which_no_model_input=0)
            d["need_embedding"] = n.height - d["with_embedding"]; d["pct_with_embedding"] = 100 * d["with_embedding"] / n.height
            cov.append(d)
    A = pd.DataFrame(acc); C = pd.DataFrame(cov)
    A.to_csv(res / "row_accounting.csv", index=False); C.to_csv(res / "embedding_coverage.csv", index=False, float_format="%.2f")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(A.T.to_string()); print(C.drop(columns="file").to_string(index=False)); print(C[C.file == "MISSING"][["site", "model"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--old-root", required=True)
    ap.add_argument("--write-lists", action="store_true"); ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.write_lists:
        write_lists(Path(a.old_root))
    if a.report:
        report(Path(a.old_root))
