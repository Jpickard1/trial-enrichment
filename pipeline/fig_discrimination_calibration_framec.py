#!/usr/bin/env python
"""Figure: discrimination across horizons (a) and calibration at 24 h (b), one organ per column.

Merges horizon_curves (fig_horizon_curves_framec.py) and calibration (fig_calibration_framec.py)
into one two-row figure with the organ order of the lead-time figure, so Figs. 2-4 read the same
way.  Nothing is recomputed: both rows read the CSVs those scripts write.

(a)  AUROC against forecast horizon, 6..72 h, three sites, 95% subject-level bootstrap bands
     (results/fm_benchmark_mgb_trained_full_metrics.csv, model 'prism').
(b)  observed 24 h event rate against calibrated risk in tenths, three sites; MGB cross-fitted
     isotonic, MIMIC-IV and eICU-CRD the MGB calibrator transported unchanged; bins with fewer
     than MIN_BIN rows omitted (results/calibration_framec_bins.csv).

Site identity is colour, line style and marker together (SITE_STYLE), so it survives greyscale.

Out: PAPER_FIGS/discrimination_calibration.{pdf,png}
Run: BENCH_ROOT=/data/nguyenha/bfm/mgb_bench_v2_full PAPER_FIGS=.../paper/figs \
         python fig_discrimination_calibration_framec.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from common import BENCH_ROOT
from fig_horizon_curves_framec import ORGAN_LABEL, PAPER_FIGS, SITE_STYLE    # also applies the shared rcParams

ORDER = ["renal", "coag", "liver", "cns", "cardio", "resp"]     # as in the lead-time figure
SITE_NAME = {"mgb": "MGB", "mimic": "MIMIC-IV", "eicu": "eICU-CRD"}
CAL_ARM = {"mgb": "oof", "mimic": "transported", "eicu": "transported"}
MIN_BIN = 50
HORIZON_TICKS = [6, 24, 48, 72]


def main() -> None:
    res = BENCH_ROOT / "results"
    perf = pd.read_csv(res / "fm_benchmark_mgb_trained_full_metrics.csv")
    perf = perf[perf.model == "prism"].assign(h=lambda x: x.horizon.str.rstrip("h").astype(int))
    cal = pd.read_csv(res / "calibration_framec_bins.csv")

    fig, axes = plt.subplots(2, 6, figsize=(7.16, 3.05), gridspec_kw={"height_ratios": [1, 1]})
    for j, organ in enumerate(ORDER):
        ax = axes[0, j]
        for site, (colour, dash, marker) in SITE_STYLE.items():
            s = perf[(perf.organ == organ) & (perf.site == site)].sort_values("h")
            ax.fill_between(s.h, s.auroc_lo, s.auroc_hi, color=colour, alpha=0.14, lw=0)
            ax.plot(s.h, s.auroc, color=colour, ls=dash, marker=marker, ms=2.4, mfc="white", mew=0.6, lw=1.0,
                    label=SITE_NAME[site])
        ax.set_title(ORGAN_LABEL[organ], pad=2)
        ax.set_xticks(HORIZON_TICKS); ax.set_xlim(3, 75); ax.set_ylim(0.6, 1.0)
        ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
        if j:
            ax.tick_params(axis="y", labelleft=False)

        ax = axes[1, j]
        ax.plot([0, 1], [0, 1], color="#9a9a9a", lw=0.5, ls=(0, (3, 2)), zorder=1)
        for site, (colour, dash, marker) in SITE_STYLE.items():
            s = cal[(cal.site == site) & (cal.organ == organ) & (cal.arm == CAL_ARM[site]) & (cal.n >= MIN_BIN)]
            ax.plot(s.mean_pred, s.obs_rate, color=colour, ls=dash, marker=marker, ms=2.4, mfc="white", mew=0.6,
                    lw=1.0, zorder=3)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0", "0.5", "1"])
        if j:
            ax.tick_params(axis="y", labelleft=False)
        for r in (0, 1):
            for side in ("top", "right"):
                axes[r, j].spines[side].set_visible(False)

    axes[0, 0].set_ylabel("AUROC")
    axes[1, 0].set_ylabel("Observed rate")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.035), fontsize=7, handlelength=2.6, columnspacing=1.8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.965), h_pad=2.6, w_pad=0.5)
    for r, (lab, xl) in enumerate([("(a)", "Forecast horizon (h)"), ("(b)", "Calibrated 24 h risk")]):
        bb = [ax.get_position() for ax in axes[r]]
        fig.text(0.005, bb[0].y1 + 0.03, lab, fontweight="bold", fontsize=8.5, va="bottom")
        fig.text((bb[0].x0 + bb[-1].x1) / 2, bb[0].y0 - 0.075, xl, ha="center", va="top", fontsize=8)
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_FIGS / f"discrimination_calibration.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {PAPER_FIGS/'discrimination_calibration.pdf'}")


if __name__ == "__main__":
    main()
