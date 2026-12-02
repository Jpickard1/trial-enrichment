#!/usr/bin/env python
"""Figure: paired dAUROC of PRISM minus each comparator, per organ x horizon task, Frame C.

Reads the paired subject-level bootstrap written by paired_delta_auroc_framec.py (family
'benchmark': the 249-feature model 'prism' against each foundation model and each floor).

Form: dot-and-interval, six small multiples (one per organ) on a shared x-axis, one row per
comparator. The job is a signed difference with its uncertainty against a reference of zero, so
position on a common scale with a marked zero line, not bars. Horizon is the only categorical
colour (slots 1 and 2) and is doubled by marker shape; comparator identity is the row label and
organ identity the panel title, so nothing rests on hue alone.

Out: paper/figs/cfm_benchmark.pdf (+ .png)
Run: conda run -n bench python fig_cfm_paired_framec.py [--site mgb]
"""
from __future__ import annotations
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from common import BENCH_ROOT, ORGANS
from fig_horizon_curves_framec import PAPER_FIGS, ORGAN_LABEL    # also applies the shared rcParams

# Foundation models first, then the two non-deep-learning floors; fixed, never re-ranked per panel.
ROWS = [("ethos", "ETHOS"), ("genhpf", "GenHPF"), ("cehrbert", "CEHR-BERT"), ("cehrgpt", "CEHR-GPT"),
        ("delphi", "Delphi-2M"), ("medstab_official", "MEDS-Tab†"), ("bag_of_codes", "Bag-of-codes†")]
HSTYLE = {"6h": ("#2a78d6", "o", +0.17, "6 h"), "24h": ("#eb6834", "s", -0.17, "24 h")}
INK = "#52514e"


def main(site: str) -> None:
    df = pd.read_csv(BENCH_ROOT / "results" / "paired_delta_auroc_framec_v2.csv")   # corrected MEDS-Tab row: paired_delta_medstab_official.py
    d = df[(df.family == "benchmark") & (df.site == site) & (df.model_a == "prism")]
    if d.empty:
        raise SystemExit(f"no benchmark rows for site={site!r}; run paired_delta_auroc_framec.py")

    fig, axes = plt.subplots(3, 2, figsize=(3.5, 5.6), sharex=True, sharey=True)
    for ax, organ in zip(axes.ravel(), ORGANS):
        ax.axvline(0, color=INK, linewidth=0.7, zorder=1)
        ax.axhline(len(ROWS) - 5 - 0.5, color="#9a9992", linewidth=0.4, zorder=0)   # models | floors
        for i, (mid, _) in enumerate(ROWS):
            y0 = len(ROWS) - 1 - i
            for h, (colour, marker, off, lab) in HSTYLE.items():
                r = d[(d.organ == organ) & (d.model_b == mid) & (d.horizon == h)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.plot([r.delta_lo, r.delta_hi], [y0 + off] * 2, color=colour, linewidth=1.0, zorder=2)
                ax.plot(r.delta, y0 + off, marker, color=colour, markersize=3.2, markeredgecolor="white",
                        markeredgewidth=0.5, linestyle="none", zorder=3, label=lab if i == 0 else None)
        ax.set_title(ORGAN_LABEL[organ], pad=2, fontsize=7.5)
        ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([lab for _, lab in ROWS][::-1], fontsize=6.5)
        ax.set_ylim(-0.6, len(ROWS) - 0.4)
        ax.grid(True, axis="x", linewidth=0.3, alpha=0.5); ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    fig.supxlabel("ΔAUROC, PRISM minus comparator (95% CI)", fontsize=8, y=0.075)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, title=None,
               bbox_to_anchor=(0.5, 0.012), fontsize=7, handletextpad=0.3, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=0.7, w_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_FIGS / f"cfm_benchmark.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {PAPER_FIGS/'cfm_benchmark.pdf'}")
    piv = d[d.organ != "mean"].assign(cell=lambda x: x.delta.map("{:+.3f}".format) + " [" + x.delta_lo.map("{:+.3f}".format)
                                      + "," + x.delta_hi.map("{:+.3f}".format) + "]")
    print(piv.pivot_table(index=["organ", "horizon"], columns="model_b", values="cell", aggfunc="first").to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="mgb")
    main(ap.parse_args().site)
