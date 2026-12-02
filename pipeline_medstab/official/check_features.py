#!/usr/bin/env python
"""Independent check of the patched meds-tab value features against the raw MEDS events.

For ~N sampled (grid row, window) pairs, spread over the six organs' at-risk rows, and 10 lab / vital codes,
recomputes count, sum, min and max of the code's numeric values directly from the events of the prepared view
(<root>/<cut>/<site>/data), with plain filtering and no meds-tab code, and compares them with the tabularized
matrices (<root>/<cut>/<site>/tabularize).  Window of a row with label time T and width W:

    expected (definition A)   events with  T - W < time <= T        ("full": every event with time <= T)

A second definition is evaluated only to explain mismatches, not to pass the check:
    anchored (definition B)   events with  e - W < time <= e,  e = the subject's last event time <= T
                              (how meds-tab's label-gated rolling window is built)
The matrices are sparse, so "no value in the window" and a stored 0 are the same thing: an empty window is
expected as 0, and min / max are taken over the non-zero values (a measured value of exactly 0 cannot be
represented; the report counts how many comparisons had one in the window).

Exit status 0 only if every (pair, code, aggregation) matches definition A.
Labels come from --bench-root (default: $BENCH_ROOT, else the v2 benchmark root mgb_bench_v2).
Refuses to overwrite an existing --out unless --force.
Run (medstab env): python check_features.py --cut hourbin --site mgb [--n 100] [--seed 0] [--out report.csv] [--force]
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
import scipy.sparse as sp

BENCH_ROOT = Path(os.environ.get("BENCH_ROOT", "/data/nguyenha/bfm/mgb_bench_v2"))
ORGANS = ("resp", "cardio", "renal", "liver", "coag", "cns")
WINDOWS = {"2h": pd.Timedelta("2h"), "12h": pd.Timedelta("12h"), "1d": pd.Timedelta("1d"), "7d": pd.Timedelta("7d"),
           "30d": pd.Timedelta("30d"), "365d": pd.Timedelta("365d"), "full": None}
CODES = ["LAB//heart_rate", "LAB//mbp", "LAB//spo2", "LAB//resp_rate", "LAB//temp_c",
         "LAB//creatinine", "LAB//platelets", "LAB//bilirubin_total", "LAB//lactate", "LAB//gcs_total"]
AGGS = ("count", "sum", "min", "max")


def load(fp: Path) -> sp.csr_matrix:
    a = np.load(fp, allow_pickle=True)
    data, row, col = a["array"]
    return sp.csr_matrix((data.astype(float), (row.astype(np.int64), col.astype(np.int64))), shape=tuple(a["shape"]))


def expected(v: np.ndarray) -> dict:
    nz = v[v != 0]          # the sparse matrices cannot tell a measured 0 from "not measured": min / max are over non-zero values
    return dict(count=float(len(v)), sum=float(v.sum()) if len(v) else 0.0, min=float(nz.min()) if len(nz) else 0.0, max=float(nz.max()) if len(nz) else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", required=True); ap.add_argument("--site", default="mgb"); ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--root", type=Path, default=Path("/data/nguyenha/bfm/medstab_official"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--bench-root", type=Path, default=BENCH_ROOT); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.out and a.out.exists() and not a.force:
        sys.exit(f"[check_features] refusing to overwrite {a.out} (pass --force)")
    view = a.root / a.cut / a.site
    split = "train" if a.site == "mgb" else "held_out"
    rng = np.random.default_rng(a.seed)
    rows = pl.read_parquet(view / "grid_rows.parquet")
    grid = pl.read_parquet(a.bench_root / "labels" / a.site / "labels_wide.parquet").filter(pl.col("sampled"))
    rows = rows.join(grid.select(["stay_id", "k"] + [f"y_{o}_24h" for o in ORGANS]), on=["stay_id", "k"])

    codes = pl.read_parquet(view / "metadata" / "codes.parquet")
    width = load(sorted((view / "tabularize" / split).glob("*/1d/value/count.npz"))[0]).shape[1]
    cands = [sorted(c for c in codes.filter(pl.col("count") >= 10)["code"].to_list() if c.endswith("/value")),
             sorted(c for c in codes["code"].to_list() if c.endswith("/value"))]
    vcols = next(c for c in cands if len(c) == width)
    col = {c: vcols.index(c + "/value") for c in CODES}

    per = -(-a.n // len(ORGANS))
    picks = []
    for o in ORGANS:
        r = rows.filter(pl.col(f"y_{o}_24h").is_not_null())
        for i in rng.choice(r.height, size=min(per, r.height), replace=False):
            picks.append({**r.row(int(i), named=True), "organ": o, "window": str(rng.choice(list(WINDOWS)))})
    out, mats, events = [], {}, {}
    for p in picks:
        sh = p["shard"]
        if sh not in events:
            events[sh] = pl.read_parquet(view / "data" / split / f"{sh}.parquet").drop_nulls("time")
        ev = events[sh].filter(pl.col("subject_id") == p["subject_id"])
        T, W = p["label_time"], WINDOWS[p["window"]]
        before = ev.filter(pl.col("time") <= T)
        e = before["time"].max()
        for code in CODES:
            x = before.filter((pl.col("code") == code) & pl.col("numeric_value").is_not_null())
            va = (x if W is None else x.filter(pl.col("time") > T - W))["numeric_value"].to_numpy().astype(float)
            vb = (x if (W is None or e is None) else x.filter(pl.col("time") > e - W))["numeric_value"].to_numpy().astype(float)
            ea, eb = expected(va), expected(vb)
            for agg in AGGS:
                key = (sh, p["window"], agg)
                if key not in mats:
                    mats[key] = load(view / "tabularize" / split / sh / p["window"] / "value" / f"{agg}.npz")
                got = float(mats[key][p["event_id"], col[code]])
                tol = lambda u, w: abs(u - w) <= 1e-4 * max(1.0, abs(w))
                out.append(dict(organ=p["organ"], shard=sh, subject_id=p["subject_id"], event_id=p["event_id"], label_time=T, window=p["window"],
                                code=code, agg=agg, matrix=got, expected=ea[agg], anchored=eb[agg], n_values=len(va),
                                match=tol(got, ea[agg]), match_anchored=tol(got, eb[agg]), zero_in_window=bool((va == 0).any()),
                                gap_min=None if e is None else (T - e).total_seconds() / 60))
    d = pd.DataFrame(out)
    if a.out:
        d.to_csv(a.out, index=False)
    pd.set_option("display.width", 220)
    print(f"{len(picks)} (row, window) pairs x {len(CODES)} codes x {len(AGGS)} aggregations = {len(d)} comparisons; "
          f"{int((d.n_values > 0).sum())} with at least one value in the window")
    print(d.groupby("agg").agg(n=("match", "size"), match=("match", "sum"), match_anchored=("match_anchored", "sum")).to_string())
    print(d.groupby("window").agg(n=("match", "size"), match=("match", "sum"), match_anchored=("match_anchored", "sum")).to_string())
    print(f"min / max comparisons with a measured 0 in the window: {int(d[d['agg'].isin(['min', 'max'])].zero_in_window.sum())}")
    bad = d[~d.match]
    if len(bad):
        print("first mismatches:"); print(bad.head(12)[["organ", "window", "code", "agg", "matrix", "expected", "anchored", "n_values", "gap_min"]].to_string(index=False))
    print("PASS" if not len(bad) else f"FAIL: {len(bad)} of {len(d)} comparisons differ from definition A ({int((~d.match_anchored).sum())} differ from the anchored definition B)")
    sys.exit(0 if not len(bad) else 1)


if __name__ == "__main__":
    main()
