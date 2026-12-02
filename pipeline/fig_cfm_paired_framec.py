#!/usr/bin/env python
"""Fig. 4: paired dAUROC of our model minus each comparator, per organ x horizon task, at one site.

Reads the paired subject-level bootstrap written by paired_delta_auroc_framec.py (family
'benchmark': the size-matched model 'prism' against each foundation model and each
non-deep-learning reference), with the MEDS-Tab row from paired_delta_medstab_official.py.

Dot-and-interval in six organ panels on a shared x-axis, one row per comparator. Horizon is coded
by the shared horizon ramp and by marker shape, so it is never confused with a site colour.

Out: PAPER_FIGS/cfm_benchmark.{pdf,png}
Run: BENCH_ROOT=<FM> python fig_cfm_paired_framec.py [--site mgb]
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from common import BENCH_ROOT
from figstyle import COL_W, GRID, HORIZON_COLOR, INK, MUTED, ORGAN_LABEL, ORGAN_ORDER, save

# Foundation models first, then the two non-deep-learning references; fixed order in every panel.
ROWS = [("ethos", "ETHOS"), ("genhpf", "GenHPF"), ("cehrbert", "CEHR-BERT"), ("cehrgpt", "CEHR-GPT"),
        ("delphi", "Delphi-2M"), ("medstab_official", "MEDS-Tab†"), ("bag_of_codes", "Bag-of-codes†")]
N_FM = 5
HSTYLE = {"6h": (HORIZON_COLOR[6], "o", +0.18, "6-h horizon"), "24h": (HORIZON_COLOR[72], "s", -0.18, "24-h horizon")}


def main(site: str) -> None:
    df = pd.read_csv(BENCH_ROOT / "results" / "paired_delta_auroc_framec_v2.csv")
    d = df[(df.family == "benchmark") & (df.site == site) & (df.model_a == "prism")]
    if d.empty:
        raise SystemExit(f"no benchmark rows for site={site!r}; run paired_delta_auroc_framec.py")

    fig, axes = plt.subplots(3, 2, figsize=(COL_W, 4.3), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.32, "wspace": 0.08})
    n = len(ROWS)
    for ax, organ in zip(axes.ravel(), ORGAN_ORDER):
        ax.axvline(0, color=INK, lw=0.6, zorder=1)
        ax.axhline(n - N_FM - 0.5, color=MUTED, lw=0.4, zorder=0)          # foundation models | references
        for i, (mid, _) in enumerate(ROWS):
            y0 = n - 1 - i
            for h, (colour, marker, off, lab) in HSTYLE.items():
                r = d[(d.organ == organ) & (d.model_b == mid) & (d.horizon == h)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.plot([r.delta_lo, r.delta_hi], [y0 + off] * 2, color=colour, lw=0.9, zorder=2,
                        solid_capstyle="butt")
                ax.plot(r.delta, y0 + off, marker, color=colour, ms=2.8, mec="white", mew=0.3, ls="none",
                        zorder=3, label=lab if i == 0 else None)
        ax.set_title(ORGAN_LABEL[organ], fontsize=7.5, pad=2)
        ax.set_yticks(range(n)); ax.set_yticklabels([lab for _, lab in ROWS][::-1], fontsize=6.5)
        ax.set_ylim(-0.6, n - 0.4)
        ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0, 0].xaxis.set_major_formatter(lambda v, _: f"{v:g}")
    fig.supxlabel("ΔAUROC, ours minus comparator (95% CI)", fontsize=7.5, x=0.55, y=0.035)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.55, 0.905),
               handlelength=1.2, handletextpad=0.3)
    save(fig, "cfm_benchmark")
    piv = d.assign(cell=lambda x: x.delta.map("{:+.3f}".format) + " [" + x.delta_lo.map("{:+.3f}".format)
                   + "," + x.delta_hi.map("{:+.3f}".format) + "]")
    print(piv.pivot_table(index=["organ", "horizon"], columns="model_b", values="cell", aggfunc="first").to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="mgb")
    main(ap.parse_args().site)
