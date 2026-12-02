#!/usr/bin/env python
"""Last-value audit of the earlier 231-feature store against PRISM's own features, on the benchmark rows.

For the 20 measures both stores carry, compares the store's `<m>_last` (aligned join, as run_prism_features_lgbm.py
reads it) with PRISM's `<m>_last` (features/prism, an as-of lookup at prediction_time) on every benchmark row.
  agree       both present and equal (|a - b| <= 1e-6 + 1e-4 |b|)
  disagree    both present and not equal; for these rows the audit asks whether the store's value equals a
              measurement of that concept for that subject taken in (prediction_time, prediction_time + 6 h],
              i.e. whether the store could still be reading the look-ahead bin.  Charted values repeat, so the
              count that matters is `n_lookahead_only`: equal to such a later measurement and to none taken in
              (prediction_time - 24 h, prediction_time]
  one-sided   present in one store only
Urine output is excluded from the look-ahead check: both stores aggregate it, so a single later measurement is not
the right comparison.  Recorded because the draft's "more than 99.6%" came from an unrecorded check on the frozen
root (2026-10-07); this is a reconstruction from its stated definition, not the original code.

Out: BENCH_ROOT/results/store231_lastvalue_audit.csv, one row per site x measure plus a pooled row per site.
Refuses to overwrite unless --force.
Run: BENCH_ROOT=... python store231_lastvalue_audit.py [--sites mgb mimic eicu] [--force]
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import polars as pl
from common import BENCH_ROOT
from probe_eval import load_grid
from run_prism_features_lgbm import site_matrix

STORE_TO_PRISM = {"hr": "heart_rate", "map": "mbp", "rr": "resp_rate", "temp": "temp_c", "gcs": "gcs_total",
                  "bilirubin": "bilirubin_total"}
LOOKAHEAD_H = 6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", nargs="+", default=["mgb", "mimic", "eicu"])
    ap.add_argument("--out", type=Path, default=BENCH_ROOT / "results" / "store231_lastvalue_audit.csv")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.out.exists() and not a.force:
        sys.exit(f"[audit] refusing to overwrite {a.out} (pass --force)")
    rows = []
    for site in a.sites:
        g = load_grid(site).select("subject_id", "stay_id", "k", "prediction_time")
        X, cols, _ = site_matrix(site)
        store = pl.DataFrame({c: X[:, i] for i, c in enumerate(cols) if c.endswith("_last")})
        prism = pl.read_parquet(BENCH_ROOT / "features" / "prism" / f"{site}.parquet")
        assert prism.height == g.height and (prism["stay_id"] == g["stay_id"]).all() and (prism["k"] == g["k"]).all()
        ev = pl.concat([pl.read_parquet(BENCH_ROOT / "harmonized" / site / f"{t}.parquet", columns=["subject_id", "time", "concept", "value"])
                        for t in ("labs", "vitals")]).filter(pl.col("subject_id").is_in(g["subject_id"].unique().implode()))
        tot = dict(n_both=0, n_agree=0, n_disagree=0, n_disagree_lookahead=0, n_lookahead_only=0)
        for sc in sorted(store.columns):
            m = STORE_TO_PRISM.get(sc[:-5], sc[:-5])
            if f"{m}_last" not in prism.columns:
                continue
            s_ = store[sc].cast(pl.Float64).fill_nan(None)
            p_ = prism[f"{m}_last"].cast(pl.Float64).fill_nan(None)
            d = g.with_columns(s=s_, p=p_)
            both = d.filter(pl.col("s").is_not_null() & pl.col("p").is_not_null())
            eq = (both["s"] - both["p"]).abs() <= 1e-6 + 1e-4 * both["p"].abs()
            dis = both.filter(~eq)
            n_look = n_only = 0
            if dis.height and m != "urine_output":
                j = (dis.join(ev.filter(pl.col("concept") == m).select("subject_id", "time", "value"), on="subject_id")
                        .filter((pl.col("value") - pl.col("s")).abs() <= 1e-6 + 1e-4 * pl.col("s").abs()))
                later = j.filter((pl.col("time") > pl.col("prediction_time"))
                                 & (pl.col("time") <= pl.col("prediction_time") + pl.duration(hours=LOOKAHEAD_H))).select("stay_id", "k").unique()
                prior = j.filter((pl.col("time") <= pl.col("prediction_time"))
                                 & (pl.col("time") > pl.col("prediction_time") - pl.duration(hours=24))).select("stay_id", "k").unique()
                n_look, n_only = later.height, later.join(prior, on=["stay_id", "k"], how="anti").height
            r = dict(site=site, measure=m, n_rows=d.height, n_store=int(s_.is_not_null().sum()), n_prism=int(p_.is_not_null().sum()),
                     n_both=both.height, n_agree=int(eq.sum()), n_disagree=dis.height, n_disagree_lookahead=n_look, n_lookahead_only=n_only,
                     agree_share=float(eq.mean()) if both.height else np.nan)
            rows.append(r)
            for k_ in tot:
                tot[k_] += r[k_]
            print(f"[{site}] {m:16s} both {r['n_both']:7d}  agree {r['agree_share']:.4f}  disagree {r['n_disagree']:6d}  "
                  f"= a measurement in the next {LOOKAHEAD_H} h: {n_look}, and none in the prior 24 h: {n_only}", flush=True)
        rows.append(dict(site=site, measure="pooled", n_rows=g.height, **tot, agree_share=tot["n_agree"] / tot["n_both"]))
        print(f"[{site}] pooled agree {tot['n_agree'] / tot['n_both']:.4f}  look-ahead matches {tot['n_disagree_lookahead']}, look-ahead only {tot['n_lookahead_only']}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(a.out, float_precision=6)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
