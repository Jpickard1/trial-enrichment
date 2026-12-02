#!/usr/bin/env python
"""Gather the official meds-tab predictions (fit.py) into the benchmark's prediction format.

Out: BENCH_ROOT/preds/<name>/<site>.parquet   subject_id, stay_id, prediction_time, p_<task>; one row per sampled
     grid row, in the row order of labels_wide (sampled), like every other model.  p is null where the row is not
     at risk for the task (the official tool is fitted and scored on at-risk rows only).
Every prediction is matched to its grid row by (shard, event_id) and its label is checked against the benchmark's.

--bench-root defaults to $BENCH_ROOT, else the v2 benchmark root mgb_bench_v2.  Its labels must match the
pipeline root's (--root): for v2 that is medstab_official_v2 (relabel_v2.py); the frozen pipeline root carries
the old respiratory labels.  check_pairing() tests the pairing for every site before any prediction is read and
exits 1 on a mismatch: every benchmark row must be in grid_rows.parquet, on the shard of its benchmark fold, and
every task's label file must agree with the benchmark on the at-risk set and the labels of the benchmark rows.
Refuses to overwrite an existing preds/<name>/<site>.parquet unless --force; every site is checked before any
is written.

Run (medstab env): python collect.py --cut floorhr --name medstab_official --sites mgb mimic eicu [--force]
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
import polars as pl

BENCH_ROOT = Path(os.environ.get("BENCH_ROOT", "/data/nguyenha/bfm/mgb_bench_v2"))
N_FOLDS = 5


def check_pairing(root: Path, cut: str, site: str, bench_root: Path) -> list[str]:
    """Problems that mean the pipeline root (root/cut/site) was not built for this benchmark root."""
    view, err = root / cut / site, []
    rows = pl.read_parquet(view / "grid_rows.parquet")
    grid = pl.read_parquet(bench_root / "labels" / site / "labels_wide.parquet").filter(pl.col("sampled"))
    fold = "fold_bench" if "fold_bench" in grid.columns else "fold"
    g = grid.join(rows.select("stay_id", "k", "shard", "event_id"), on=["stay_id", "k"], how="left")
    if (n := g["shard"].null_count()):
        err.append(f"{n} of {grid.height} benchmark rows are not in {view / 'grid_rows.parquet'}")
    g = g.filter(pl.col("shard").is_not_null())
    if (n := (g["shard"].str.slice(1, 1).cast(pl.Int64) != g[fold].cast(pl.Int64)).sum()):
        err.append(f"{n} benchmark rows sit on a shard other than their {fold}")
    split = "train" if site == "mgb" else "held_out"
    for td in sorted((view / "tasks").iterdir()):
        task = td.name
        lab = pl.concat([pl.read_parquet(f).select("event_id", "boolean_value").with_columns(shard=pl.lit(f.stem))
                         for f in sorted((td / "labels" / split).glob("*.parquet"))])
        j = g.filter(pl.col(f"y_{task}").is_not_null()).join(lab, on=["shard", "event_id"], how="left")
        if (n := j["boolean_value"].null_count()):
            err.append(f"{task}: {n} at-risk benchmark rows have no label in the pipeline root")
        j = j.filter(pl.col("boolean_value").is_not_null())
        if (n := (j["boolean_value"].cast(pl.Int8) != j[f"y_{task}"].cast(pl.Int8)).sum()):
            err.append(f"{task}: {n} labels differ from the benchmark's")
        extra = lab.join(g.filter(pl.col(f"y_{task}").is_null()).select("shard", "event_id"), on=["shard", "event_id"], how="semi")
        if extra.height:
            err.append(f"{task}: {extra.height} benchmark rows not at risk in the benchmark are labelled in the pipeline root")
    return err


def main() -> None:
    global BENCH_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", required=True); ap.add_argument("--name", required=True); ap.add_argument("--sites", nargs="+", default=["mgb"])
    ap.add_argument("--root", type=Path, default=Path("/data/nguyenha/bfm/medstab_official")); ap.add_argument("--models", default="models")
    ap.add_argument("--bench-root", type=Path, default=BENCH_ROOT, help="benchmark root whose rows and labels the predictions are collected onto")
    ap.add_argument("--force", action="store_true", help="overwrite existing prediction files")
    a = ap.parse_args()
    BENCH_ROOT = a.bench_root
    clash = [BENCH_ROOT / "preds" / a.name / f"{site}.parquet" for site in a.sites]
    clash = [p for p in clash if p.exists()]
    if clash and not a.force:
        sys.exit(f"[collect] refusing to overwrite {', '.join(map(str, clash))} (pass --force or another --name)")
    bad = {site: e for site in a.sites if (e := check_pairing(a.root, a.cut, site, BENCH_ROOT))}
    if bad:
        for site, e in bad.items():
            print(f"[collect] {site}: pipeline root {a.root / a.cut} does not match benchmark root {BENCH_ROOT}:", *e, sep="\n    ", file=sys.stderr)
        sys.exit("[collect] root pairing check failed; nothing written (for mgb_bench_v2 use --root /data/nguyenha/bfm/medstab_official_v2)")
    print(f"[collect] pairing ok: {a.root / a.cut} <-> {BENCH_ROOT}", flush=True)
    for site in a.sites:
        rows = pl.read_parquet(a.root / a.cut / site / "grid_rows.parquet")
        grid = pl.read_parquet(BENCH_ROOT / "labels" / site / "labels_wide.parquet").filter(pl.col("sampled"))
        out = grid.select("subject_id", "stay_id", "k", "prediction_time")
        for task_dir in sorted((a.root / a.cut / a.models / site).iterdir()):
            task, parts = task_dir.name, []
            for k in (range(N_FOLDS) if site == "mgb" else [0]):
                fp = task_dir / f"fold{k}" / "held_out_predictions.parquet"
                if not fp.exists():
                    print(f"[collect] MISSING {site}/{task}/fold{k}"); continue
                p = pl.read_parquet(fp)
                shards = [f"f{k}a", f"f{k}s"] if site == "mgb" else [f"f{j}" for j in range(N_FOLDS)]
                # predictions are concatenated in shard order; recover the shard from the task label files
                lab = pl.concat([pl.read_parquet(a.root / a.cut / site / "tasks" / task / "labels" / ("train" if site == "mgb" else "held_out") / f"{s}.parquet")
                                   .with_columns(shard=pl.lit(s)) for s in shards])
                assert lab.height == p.height and (lab["event_id"] == p["event_id"]).all() and (lab["subject_id"] == p["subject_id"]).all()
                parts.append(lab.select("shard", "event_id", y="boolean_value").with_columns(p=p["predicted_boolean_probability"]))
            if not parts:
                continue
            d = pl.concat(parts).join(rows.select("stay_id", "k", "shard", "event_id"), on=["shard", "event_id"], how="left")
            n_all = d.height
            d = d.join(grid.select("stay_id", "k"), on=["stay_id", "k"], how="semi")     # rows that left the benchmark (relabel_v2.py)
            if d.height < n_all:
                print(f"[collect] {site}/{task}: {n_all - d.height} scored rows are not benchmark rows of {BENCH_ROOT.name}; dropped")
            chk = d.join(grid.select("stay_id", "k", f"y_{task}"), on=["stay_id", "k"])
            assert chk.height == d.height and (chk["y"].cast(pl.Int8) == chk[f"y_{task}"].cast(pl.Int8)).all(), f"label mismatch {site}/{task}"
            out = out.join(d.select("stay_id", "k", pl.col("p").cast(pl.Float64).alias(f"p_{task}")), on=["stay_id", "k"], how="left")
            print(f"[collect] {site}/{task}: {d.height} predictions")
        dst = BENCH_ROOT / "preds" / a.name / f"{site}.parquet"; dst.parent.mkdir(parents=True, exist_ok=True)
        assert (out["stay_id"] == grid["stay_id"]).all() and (out["k"] == grid["k"]).all()
        out.drop("k").write_parquet(dst)
        print(f"[collect] wrote {dst}")


if __name__ == "__main__":
    main()
