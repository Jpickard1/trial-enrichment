#!/usr/bin/env python
"""Figure: reliability of the calibrated 24h risk at the three sites, Frame C.

The probabilities are exactly the ones the enrichment analysis thresholds (enrichment_framec.py):
  MGB          isotonic, cross-fitted on the stored folds           (arm 'oof')
  MIMIC / eICU the MGB isotonic calibrator transported unchanged    (arm 'transported')
  MIMIC / eICU isotonic cross-fitted on the target site, upper bound (arm 'refit', table only)
load() and calibrate() are imported from enrichment_framec.py so the two cannot drift.

Form: six small multiples (one per organ), three site series each, shared axes. The job is
agreement between predicted and observed risk, and it has to be per organ: pooled over organs the
external sites look calibrated only because cardiovascular over-prediction and respiratory
under-prediction cancel. Vertical rules mark the enrichment thresholds P > 0.3 / 0.5 / 0.7.
The numbers behind every point are written to the CSVs, so nothing is colour-only.

Out: paper/figs/calibration.pdf (+ .png)
     BENCH_ROOT/results/calibration_framec_bins.csv     reliability bins, per site x organ x arm
     BENCH_ROOT/results/calibration_framec_summary.csv  ECE, mean predicted, observed rate, Brier
Run: conda run -n bench python fig_calibration_framec.py [--model prism] [--horizon 24]
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression
from common import BENCH_ROOT, ORGANS, SITES, N_FOLDS
from enrichment_framec import load, calibrate, THRESHOLDS
from fig_horizon_curves_framec import PAPER_FIGS, SITE_STYLE, ORGAN_LABEL     # also applies the shared rcParams

EDGES = np.linspace(0.0, 1.0, 11)
MIN_BIN = 50                    # bins with fewer rows are tabulated but not drawn
SITE_LABEL = {"mgb": "MGB (cross-fitted)", "mimic": "MIMIC-IV (transported)",
              "eicu": "eICU-CRD (transported)"}


def bins(p: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    b = np.clip(np.digitize(p, EDGES[1:-1]), 0, len(EDGES) - 2)
    g = pd.DataFrame({"bin": b, "p": p, "y": y}).groupby("bin")
    return g.agg(n=("y", "size"), mean_pred=("p", "mean"), obs_rate=("y", "mean")).reset_index()


def summary(p: np.ndarray, y: np.ndarray) -> dict:
    t = bins(p, y)
    return dict(n=len(y), mean_pred=float(p.mean()), obs_rate=float(y.mean()),
                ece=float((t.n * (t.mean_pred - t.obs_rate).abs()).sum() / t.n.sum()),
                brier=float(np.mean((p - y) ** 2)))


def main(model: str, horizon: int) -> None:
    rows, summ, pooled, mgb_iso = [], [], {}, {}
    for site in SITES:
        d = load(site, model, horizon)
        for organ in ORGANS:
            y_col, p_col = f"y_{organ}_{horizon}h", f"p_{organ}_{horizon}h"
            sub = d[d[y_col].notna() & d[p_col].notna()]
            y, raw = sub[y_col].to_numpy(int), sub[p_col].to_numpy(float)
            arms = {}
            if site == "mgb":
                arms["oof"] = calibrate(raw, y, sub["fold"].to_numpy())
                mgb_iso[organ] = IsotonicRegression(out_of_bounds="clip").fit(raw, y)
            else:
                arms["transported"] = mgb_iso[organ].predict(raw)
                arms["refit"] = calibrate(raw, y, np.arange(len(sub)) % N_FOLDS)
            for arm, p in arms.items():
                rows.append(bins(p, y).assign(site=site, organ=organ, arm=arm))
                summ.append(dict(site=site, organ=organ, arm=arm, **summary(p, y)))
                pooled.setdefault((site, arm), []).append((p, y))
    for (site, arm), parts in pooled.items():
        p, y = np.concatenate([a for a, _ in parts]), np.concatenate([b for _, b in parts])
        rows.append(bins(p, y).assign(site=site, organ="pooled", arm=arm))
        summ.append(dict(site=site, organ="pooled", arm=arm, **summary(p, y)))

    tab = pd.concat(rows, ignore_index=True)
    tab["bin_lo"], tab["bin_hi"] = EDGES[tab.bin], EDGES[tab.bin + 1]
    res = BENCH_ROOT / "results"
    tab[["site", "organ", "arm", "bin_lo", "bin_hi", "n", "mean_pred", "obs_rate"]].to_csv(
        res / "calibration_framec_bins.csv", index=False, float_format="%.6f")
    sm = pd.DataFrame(summ)
    sm.to_csv(res / "calibration_framec_summary.csv", index=False, float_format="%.6f")

    fig, axes = plt.subplots(2, 3, figsize=(3.5, 3.25), sharex=True, sharey=True)
    for ax, organ in zip(axes.ravel(), ORGANS):
        ax.plot([0, 1], [0, 1], color="#52514e", linewidth=0.6, linestyle=(0, (4, 3)), zorder=1)
        for t in THRESHOLDS:                               # the enrichment operating thresholds
            ax.axvline(t, color="#9a9992", linewidth=0.45, zorder=0)
        for site, (colour, dash, marker) in SITE_STYLE.items():
            arm = "oof" if site == "mgb" else "transported"
            s = tab[(tab.site == site) & (tab.organ == organ) & (tab.arm == arm) & (tab.n >= MIN_BIN)]
            ax.plot(s.mean_pred, s.obs_rate, color=colour, linestyle=dash, marker=marker, linewidth=1.0,
                    markersize=2.6, markerfacecolor="white", markeredgewidth=0.7, label=SITE_LABEL[site], zorder=3)
        ax.set_title(ORGAN_LABEL[organ], pad=2, fontsize=7.5)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"]); ax.set_yticklabels(["0", "0.5", "1"])
        ax.grid(True, linewidth=0.3, alpha=0.5); ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.supxlabel("Calibrated risk (24 h)", fontsize=8, y=0.2)
    fig.supylabel("Observed event rate", fontsize=8, x=0.02)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1, frameon=False, handlelength=2.6,
               bbox_to_anchor=(0.5, -0.02), fontsize=7)
    fig.tight_layout(rect=(0.02, 0.2, 1, 1), h_pad=1.4, w_pad=0.5)
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_FIGS / f"calibration.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {PAPER_FIGS/'calibration.pdf'}")
    pd.set_option("display.width", 200)
    print(sm.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="prism")
    ap.add_argument("--horizon", type=int, default=24)
    a = ap.parse_args()
    main(a.model, a.horizon)
