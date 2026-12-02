#!/usr/bin/env python
"""Paired subject-level bootstrap of dAUROC = AUROC(PRISM) - AUROC(competitor), MGB out-of-fold.

For every competitor and every organ x horizon task the SAME subjects are resampled for both
models in each of N_BOOT replicates (a row's weight is the multiplicity of its subject in the
replicate), dAUROC is computed on each resample, and we report the 95% percentile CI and the
bootstrap p-value = fraction of resamples with dAUROC <= 0.  The same replicate is used for all
12 tasks of a pair, so the mean over tasks (rows organ='mean') is a proper paired CI as well.

Outputs (paper/tables): paired_delta_auroc.csv, tbl_paired_delta.tex (PRISM vs ETHOS).
"""
from __future__ import annotations
import numpy as np, pandas as pd, polars as pl
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from pathlib import Path
from common import BENCH_ROOT, SEED
from probe_eval import TASKS

N_BOOT, SITE, MODEL_A = 1000, "mgb", "prism_features_lgbm"
COMPETITORS = ["ethos", "medstab", "cehrgpt", "cehrbert", "genhpf", "delphi"]
LABEL = {"prism_features_lgbm": "PRISM", "ethos": "ETHOS", "medstab": "MEDS-Tab", "cehrgpt": "CEHR-GPT",
         "cehrbert": "CEHR-BERT", "genhpf": "GenHPF", "delphi": "Delphi"}
ORGAN_LABEL = {"resp": "Respiratory", "cardio": "Cardiovascular", "renal": "Renal",
               "liver": "Hepatic", "coag": "Coagulation", "cns": "CNS"}
ORGAN_ORDER = ["resp", "cardio", "renal", "liver", "coag", "cns"]
PAPER = Path(__file__).resolve().parents[1] / "paper" / "tables"
KEYS = ["subject_id", "stay_id", "prediction_time"]


def load_pair(model_b: str) -> pd.DataFrame:
    lab = pl.read_parquet(BENCH_ROOT / "labels" / SITE / "labels_wide.parquet").filter(pl.col("sampled"))
    a = pl.read_parquet(BENCH_ROOT / "preds" / MODEL_A / f"{SITE}.parquet").select(KEYS + [f"p_{t}" for t in TASKS]) \
          .rename({f"p_{t}": f"a_{t}" for t in TASKS})
    b = pl.read_parquet(BENCH_ROOT / "preds" / model_b / f"{SITE}.parquet").select(KEYS + [f"p_{t}" for t in TASKS]) \
          .rename({f"p_{t}": f"b_{t}" for t in TASKS})
    return lab.select(KEYS + [f"y_{t}" for t in TASKS]).join(a, on=KEYS, how="inner").join(b, on=KEYS, how="inner").to_pandas()


def one_pair(model_b: str) -> list[dict]:
    df = load_pair(model_b)
    subj, inv = np.unique(df["subject_id"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(SEED)                      # same replicates for every competitor
    picks = [np.bincount(rng.integers(0, len(subj), len(subj)), minlength=len(subj)) for _ in range(N_BOOT)]
    point, boots = {}, {}
    for t in TASKS:
        y, pa, pb = df[f"y_{t}"].to_numpy(float), df[f"a_{t}"].to_numpy(float), df[f"b_{t}"].to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(pa) & np.isfinite(pb)
        y, pa, pb, iv = y[ok].astype(int), pa[ok], pb[ok], inv[ok]
        point[t] = (roc_auc_score(y, pa), roc_auc_score(y, pb), int(ok.sum()), len(np.unique(iv)))
        d = np.full(N_BOOT, np.nan)
        for i, cnt in enumerate(picks):
            w = cnt[iv].astype(float)
            if w.sum() == 0 or len(np.unique(y[w > 0])) < 2:
                continue
            d[i] = roc_auc_score(y, pa, sample_weight=w) - roc_auc_score(y, pb, sample_weight=w)
        boots[t] = d
    rows = []
    def row(organ, horizon, aa, ab, d):
        return dict(model_a=LABEL[MODEL_A], model_b=LABEL[model_b], organ=organ, horizon=horizon,
                    auroc_a=aa, auroc_b=ab, delta=aa - ab,
                    delta_lo=float(np.nanpercentile(d, 2.5)), delta_hi=float(np.nanpercentile(d, 97.5)),
                    p_value=float(np.nanmean(d <= 0)))
    for t in TASKS:
        organ, h = t.rsplit("_", 1)
        aa, ab, _, _ = point[t]
        rows.append(row(organ, h, aa, ab, boots[t]))
    for h in ["6h", "24h", "all"]:
        ts = [t for t in TASKS if h == "all" or t.endswith(f"_{h}")]
        aa = np.mean([point[t][0] for t in ts]); ab = np.mean([point[t][1] for t in ts])
        rows.append(row("mean", h, aa, ab, np.nanmean(np.stack([boots[t] for t in ts]), axis=0)))
    print(f"[{model_b}] rows={point[TASKS[0]][2]:,} subjects={point[TASKS[0]][3]:,} "
          f"mean dAUROC 6h={rows[-3]['delta']:+.3f} [{rows[-3]['delta_lo']:+.3f},{rows[-3]['delta_hi']:+.3f}] "
          f"24h={rows[-2]['delta']:+.3f} [{rows[-2]['delta_lo']:+.3f},{rows[-2]['delta_hi']:+.3f}]", flush=True)
    return rows


def make_tex(df: pd.DataFrame) -> str:
    e = df[(df.model_b == "ETHOS")].set_index(["organ", "horizon"])
    def cell(o, h):
        r = e.loc[(o, h)]
        star = "" if r.delta_lo > 0 or r.delta_hi < 0 else r"$^{\,\mathrm{ns}}$"
        return (f"{r.auroc_a:.3f} & {r.auroc_b:.3f} & "
                f"{r.delta:+.3f} [{r.delta_lo:+.3f}, {r.delta_hi:+.3f}]{star} & {r.p_value:.3f}")
    lines = []
    for h, title in [("6h", r"\textit{6\,h horizon}"), ("24h", r"\textit{24\,h horizon}")]:
        lines.append(r"\multicolumn{5}{l}{" + title + r"} \\")
        for o in ORGAN_ORDER:
            lines.append(rf"\quad {ORGAN_LABEL[o]} & {cell(o, h)} \\")
        lines.append(rf"\quad \textit{{Mean}} & {cell('mean', h)} \\")
    return r"""\begin{table}[!t]
\caption{Paired Subject-Level Bootstrap of PRISM Minus ETHOS AUROC (MGB Out-of-Fold)}
\label{tab:paired_delta}
\centering
\footnotesize
\begin{tabular}{lcccc}
\hline
\textbf{Organ} & \textbf{PRISM} & \textbf{ETHOS} & \textbf{$\Delta$AUROC [95\% CI]} & \textbf{$p$} \\
\hline
""" + "\n".join(lines) + r"""
\hline
\end{tabular}

\vspace{2pt}
\parbox{\linewidth}{\footnotesize $\Delta$AUROC = AUROC(PRISM) $-$ AUROC(ETHOS) on identical rows,
labels and prediction times (MGB out-of-fold, GroupKFold(5) by subject). Confidence intervals are
2.5th/97.5th percentiles of 1000 paired subject-level bootstrap replicates: in each replicate the same
resampled subjects (with all their rows) are used for both models. $p$ is the one-sided bootstrap
$p$-value, the fraction of replicates in which $\Delta$AUROC $\leq 0$ (0.000 means no replicate; values
near 1 indicate an ETHOS advantage). ns = interval includes zero. The mean rows average the six
organ-level $\Delta$AUROCs within each replicate. Every competitor in Table~\ref{tab:fm} is covered in
\texttt{paper/tables/paired\_delta\_auroc.csv}.}
\end{table}
"""


def main():
    rows = [r for rs in Parallel(n_jobs=len(COMPETITORS), backend="loky")(delayed(one_pair)(m) for m in COMPETITORS) for r in rs]
    df = pd.DataFrame(rows, columns=["model_a", "model_b", "organ", "horizon", "auroc_a", "auroc_b",
                                     "delta", "delta_lo", "delta_hi", "p_value"])
    PAPER.mkdir(parents=True, exist_ok=True)
    df.to_csv(PAPER / "paired_delta_auroc.csv", index=False, float_format="%.6f")
    (PAPER / "tbl_paired_delta.tex").write_text(make_tex(df))
    pd.set_option("display.width", 200)
    print(df[df.model_b == "ETHOS"].to_string(index=False))
    print(f"\nwrote {PAPER/'paired_delta_auroc.csv'} and {PAPER/'tbl_paired_delta.tex'}")


if __name__ == "__main__":
    main()
