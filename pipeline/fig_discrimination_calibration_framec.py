#!/usr/bin/env python
"""Fig. 2: discrimination across horizons (a) and calibration at 24 h (b), one organ per column.

(a)  AUROC against forecast horizon, 6..72 h, three sites, 95% subject-level bootstrap bands
     (results/fm_benchmark_mgb_trained_full_metrics.csv, model 'prism').
(b)  observed 24 h event rate against calibrated risk in tenths, three sites; MGB cross-fitted
     isotonic, MIMIC-IV and eICU-CRD the MGB calibrator transported unchanged; bins with fewer
     than MIN_BIN rows omitted (results/calibration_framec_bins.csv).

Out: PAPER_FIGS/discrimination_calibration.{pdf,png}
Run: BENCH_ROOT=<F> python fig_discrimination_calibration_framec.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from common import BENCH_ROOT
from figstyle import (GRID, MUTED, ORGAN_LABEL, ORGAN_ORDER, PAGE_W, SITE_NAME, SITE_STYLE,
                      panel_label, save)

CAL_ARM = {"mgb": "oof", "mimic": "transported", "eicu": "transported"}
MIN_BIN = 50
HORIZON_TICKS = [6, 24, 48, 72]


def main() -> None:
    res = BENCH_ROOT / "results"
    perf = pd.read_csv(res / "fm_benchmark_mgb_trained_full_metrics.csv")
    perf = perf[perf.model == "prism"].assign(h=lambda x: x.horizon.str.rstrip("h").astype(int))
    cal = pd.read_csv(res / "calibration_framec_bins.csv")

    fig, axes = plt.subplots(2, 6, figsize=(PAGE_W, 3.2), gridspec_kw={"hspace": 0.55, "wspace": 0.12})
    for j, organ in enumerate(ORGAN_ORDER):
        ax = axes[0, j]
        for site, (colour, dash, marker) in SITE_STYLE.items():
            s = perf[(perf.organ == organ) & (perf.site == site)].sort_values("h")
            ax.fill_between(s.h, s.auroc_lo, s.auroc_hi, color=colour, alpha=0.18, lw=0)
            ax.plot(s.h, s.auroc, color=colour, ls=dash, marker=marker, ms=2.6, mfc="white", mew=0.7,
                    label=SITE_NAME[site])
        ax.set_title(ORGAN_LABEL[organ])
        ax.set_xticks(HORIZON_TICKS); ax.set_xlim(2, 76)
        ax.set_ylim(0.6, 1.0); ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        if j:
            ax.tick_params(axis="y", labelleft=False)

        ax = axes[1, j]
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
        for site, (colour, dash, marker) in SITE_STYLE.items():
            s = cal[(cal.site == site) & (cal.organ == organ) & (cal.arm == CAL_ARM[site]) & (cal.n >= MIN_BIN)]
            ax.plot(s.mean_pred, s.obs_rate, color=colour, ls=dash, marker=marker, ms=2.6, mfc="white",
                    mew=0.7, zorder=3)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"])
        if j:
            ax.tick_params(axis="y", labelleft=False)

    axes[0, 0].set_ylabel("AUROC")
    axes[1, 0].set_ylabel("Observed event rate")
    fig.canvas.draw()                                   # settle the equal-aspect boxes before placing text
    for r, xl in enumerate(["Forecast horizon (h)", "Calibrated 24-h risk"]):
        bb = [ax.get_position() for ax in axes[r]]
        fig.text((bb[0].x0 + bb[-1].x1) / 2, bb[0].y0 - 0.085, xl, ha="center", va="top")
        panel_label(fig, axes[r, 0], "(a)" if r == 0 else "(b)", dx=-0.035, dy=0.035)
    top = axes[0, 0].get_position().y1
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, top + 0.06))
    save(fig, "discrimination_calibration")


if __name__ == "__main__":
    main()
