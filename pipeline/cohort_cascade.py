#!/usr/bin/env python
"""Enrichment cascade: SIRS screen -> suspected infection -> calibrated organ prediction.

Each stage is an enrollment rule scored like every other rule in the paper (enrichment_framec):
a stay is enrolled at its first at-risk grid point meeting the rule, and the enrollment is a
true positive when the organ fails within 24 h of that point.  Stages are nested, evaluated on
ALL at-risk rows of the site so the first stages are not pre-filtered:
    0  every at-risk stay, enrolled at its first at-risk point (no screen)
    1  SIRS >= 2 in the 24 h ending at t_k                          (comparator_flags6h)
    2  stage 1 AND suspected infection on record at t_k             (sepsis_rows `sepsis`)
    3  stage 2 AND calibrated PRISM risk > 0.3 / 0.5 / 0.7
The infection step is the Seymour culture-plus-antibiotic definition, not a SIRS/SOFA proxy.
MGB uses the cross-fitted isotonic calibrator, MIMIC-IV the MGB calibrator transported.  eICU-CRD
is omitted: it has no usable suspected-infection flag.

Out: results/sepsis_primary/cascade.csv
Run: conda run -n bench python cohort_cascade.py [--model prism]
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import polars as pl
from sklearn.isotonic import IsotonicRegression
from common import BENCH_ROOT, ORGANS
from cohort import out_dir, row_flags
from enrichment_framec import load, onset_k, calibrate, stay_table, summarise, boot, LABEL

HORIZON = 24


def main(model: str) -> None:
    rows, iso = [], {}
    for site in ("mgb", "mimic"):
        sirs = pl.read_parquet(BENCH_ROOT / "sofa" / site / "comparators6h.parquet").select("stay_id", "k", "sirs").to_pandas()
        d = (load(site, model, HORIZON).merge(sirs, on=["stay_id", "k"], how="left")
             .merge(row_flags(site, "sepsis").to_pandas().rename(columns={"keep": "si"}), on=["stay_id", "k"], how="left"))
        for organ in ORGANS:
            y_col, p_col = f"y_{organ}_{HORIZON}h", f"p_{organ}_{HORIZON}h"
            sub = d[d[y_col].notna() & d[p_col].notna()].copy().rename(columns={y_col: "y"})
            sub["y"] = sub["y"].astype(int)
            raw = sub[p_col].to_numpy(float)
            if site == "mgb":
                p = calibrate(raw, sub["y"].to_numpy(), sub["fold"].to_numpy())
                iso[organ] = IsotonicRegression(out_of_bounds="clip").fit(raw, sub["y"].to_numpy())
            else:
                p = iso[organ].predict(raw)
            onset = onset_k(d, organ)
            s1 = sub["sirs"].fillna(0).to_numpy() >= 2
            s2 = s1 & sub["si"].fillna(False).to_numpy(bool)
            stages = [("0 all at-risk stays", np.ones(len(sub), bool)), ("1 SIRS>=2", s1), ("2 + suspected infection", s2)]
            stages += [(f"3 + PRISM P>{t}", s2 & (p >= t)) for t in (0.3, 0.5, 0.7)]
            n_cases = None
            for name, flag in stages:
                st = stay_table(sub, flag, onset); r = summarise(st)
                n_cases = n_cases or r["n_cases"]
                rows.append(dict(site=site, organ=organ, organ_label=LABEL[organ], stage=name, n_stays=r["n_stays"], n_cases=r["n_cases"],
                                 n_flagged=r["n_flagged"], n_tp=r["n_tp"], precision=r["precision"], recall=r["recall"], nns=r["nns"],
                                 **(boot(st, keys=("precision", "recall")) if r["n_flagged"] else {})))
            print(f"[{site}/{organ}] " + "  ".join(f"{x['stage'][:1]}:" + (f"{x['precision']:.3f}" if x["n_flagged"] else "no stays flagged") for x in rows[-6:]), flush=True)
    df = pd.DataFrame(rows)
    df["precision_step_ratio"] = df.groupby(["site", "organ"]).precision.transform(lambda x: x / x.shift(1))
    out = out_dir("sepsis") / "cascade.csv"; df.to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="prism")
    main(ap.parse_args().model)
