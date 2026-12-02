#!/usr/bin/env python
"""Figure: AUROC against forecast horizon, six organ panels, three sites, Frame C.

Form: small multiples. The job is change-over-x (discrimination against horizon) with a
categorical identity (site), one measure, so it is a line chart per panel with a shared y-axis,
not a grouped bar chart and not two y-scales.

Colour: three categorical slots taken in fixed order from the data-viz reference palette
(blue, orange, aqua). Site identity is carried by colour AND line style, so the figure survives
greyscale print and colour-vision deficiency without relying on hue alone. The palette validator
is a node script and node is not installed on this machine, so these are the reference instance's
own pre-validated steps, used unchanged rather than re-stepped.

Out: paper/figs/horizon_curves.pdf (+ .png)
Run: conda run -n bench python fig_horizon_curves_framec.py [--model prism]
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from common import BENCH_ROOT, ORGANS, HORIZONS_H

# this checkout, not ~/MGB-main; PAPER_FIGS=... redirects the figures (scripts/reproduce_all.sh)
PAPER_FIGS = Path(os.environ.get("PAPER_FIGS", Path(__file__).resolve().parents[1] / "paper" / "figs"))
ORGAN_LABEL = {"resp": "Respiratory", "cardio": "Cardiovascular", "renal": "Renal",
               "liver": "Hepatic", "coag": "Coagulation", "cns": "Neurologic"}
SITE_LABEL = {"mgb": "MGB (internal, out-of-fold)", "mimic": "MIMIC-IV (external)",
              "eicu": "eICU-CRD (external)"}
# Categorical slots 1, 2, 3, in fixed order. Never cycled, never reassigned by rank.
SITE_STYLE = {"mgb": ("#2a78d6", "-", "o"), "mimic": ("#eb6834", "--", "s"),
              "eicu": ("#1baf7a", ":", "^")}

# IEEE column metrics: a figure* is 7.16 in wide, and body text lands near 8 pt after placement.
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.3, "lines.markersize": 3.0,
})


def main(model: str) -> None:
    df = pd.read_csv(BENCH_ROOT / "results" / "fm_benchmark_mgb_trained_full_metrics.csv")
    d = df[df["model"] == model].copy()
    d["h"] = d["horizon"].str.rstrip("h").astype(int)
    if d.empty:
        raise SystemExit(f"no rows for model={model!r}")

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.1), sharex=True, sharey=True)
    for ax, organ in zip(axes.ravel(), ORGANS):
        for site, (colour, dash, marker) in SITE_STYLE.items():
            s = d[(d.organ == organ) & (d.site == site)].sort_values("h")
            if s.empty:
                continue
            # Band first, line on top, so the CI never sits over its own series.
            ax.fill_between(s["h"], s["auroc_lo"], s["auroc_hi"], color=colour, alpha=0.14, linewidth=0)
            ax.plot(s["h"], s["auroc"], color=colour, linestyle=dash, marker=marker,
                    markerfacecolor="white", markeredgewidth=0.8, label=SITE_LABEL[site])
        ax.set_title(ORGAN_LABEL[organ], pad=3)
        ax.grid(True, linewidth=0.35, alpha=0.5)       # recessive grid
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([6, 24, 48, 72])

    axes[0, 0].set_ylim(0.55, 1.0)
    for ax in axes[1, :]:
        ax.set_xlabel("Forecast horizon (h)")
    for ax in axes[:, 0]:
        ax.set_ylabel("AUROC")
    # One legend for the whole figure: three series, so identity is named once, not per panel.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.045, 1, 1))

    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_FIGS / f"horizon_curves.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {PAPER_FIGS/'horizon_curves.pdf'}")

    # The table view the figure stands on, so the numbers are never colour-only.
    piv = d.pivot_table(index=["organ", "h"], columns="site", values="auroc").round(3)
    print(piv.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="prism")
    main(ap.parse_args().model)
