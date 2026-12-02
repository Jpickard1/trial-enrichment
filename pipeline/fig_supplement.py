#!/usr/bin/env python
"""Supplementary figures S1-S4.

  censoring      Fig. S1  mean AUROC under the two censoring conventions, and the rows kept
                          (results/fixes3_censoring.csv in this repository)
  thresholds     Fig. S2  PPV against stay-level sensitivity at P > 0.3, 0.5, 0.7, MGB
                          (<F>/results/enrichment_framec_v2.csv, enrichment_framec_v2.py)
  matched        Fig. S3  fold in PPV over each comparator at matched sensitivity, MGB
                          (<F>/results/enrichment_framec_v2.csv)
  fm_benchmark   Fig. S4  AUROC heat map of every benchmark model at the three sites
                          (results/fixes3_benchmark_metrics.csv, with the GenHPF rows taken from
                          --genhpf-metrics: the manuscript reports SimCLR GenHPF, and the committed
                          CSV holds the superseded supervised run; see docs/REPRODUCE.md)

Run from pipeline/:
  BENCH_ROOT=<F> python fig_supplement.py [--genhpf-metrics <FM>/results/<metrics>.csv] [FIG ...]
With no FIG, every figure whose inputs exist is drawn.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from common import BENCH_ROOT
from figstyle import (GRID, INK, MUTED, ORGAN_LABEL, ORGAN_ORDER, PAGE_W, SITE_NAME, SITE_STYLE,
                      panel_label, save)

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
OURS = SITE_STYLE["mgb"][0]
ORGAN_SHORT = {"renal": "Ren", "coag": "Coag", "liver": "Hep", "cns": "Neur", "cardio": "CV", "resp": "Resp"}


# --- Fig. S1: censoring convention -------------------------------------------------------------
def censoring() -> None:
    c = pd.read_csv(RESULTS / "fixes3_censoring.csv")
    mean = c.groupby(["site", "horizon_h"])[["auroc_observed_part", "auroc_fully_observed"]].mean()
    kept = c.groupby(["site", "horizon_h"]).apply(
        lambda x: 100 * x.n_fully_observed.sum() / x.n_observed_part.sum(), include_groups=False)
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W, 2.3), gridspec_kw={"wspace": 0.35})
    titles = ["Observed part", "Full window only", "Rows kept"]
    for site, (colour, dash, marker) in SITE_STYLE.items():
        h = mean.loc[site].index
        kw = dict(color=colour, ls=dash, marker=marker, ms=2.8, mfc="white", mew=0.7, label=SITE_NAME[site])
        axes[0].plot(h, mean.loc[site, "auroc_observed_part"], **kw)
        axes[1].plot(h, mean.loc[site, "auroc_fully_observed"], **kw)
        axes[2].plot(kept.loc[site].index, kept.loc[site].values, **kw)
    lo = float(np.floor(mean.min().min() * 50) / 50)
    for k, ax in enumerate(axes):
        ax.set_title(titles[k]); ax.set_xticks([6, 24, 48, 72]); ax.set_xlim(2, 76)
        ax.set_xlabel("Horizon (h)")
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        if k < 2:
            ax.set_ylim(lo, 0.92)
    axes[0].sharey(axes[1])
    axes[0].set_ylabel("Mean AUROC"); axes[2].set_ylabel("Rows kept (%)"); axes[2].set_ylim(0, 100)
    fig.canvas.draw()
    for ax, lab in zip(axes, "abc"):
        panel_label(fig, ax, f"({lab})", dx=-0.045, dy=0.03)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.12))
    save(fig, "suppfig_censoring")


# --- Figs. S2, S3: enrichment at MGB ----------------------------------------------------------------
def _enrichment() -> pd.DataFrame:
    e = pd.read_csv(BENCH_ROOT / "results" / "enrichment_framec_v2.csv")
    if "subset" in e:
        e = e[e.subset.fillna("all") == "all"]
    return e[e.site == "mgb"]


def thresholds() -> None:
    e = _enrichment()
    fig, axes = plt.subplots(2, 3, figsize=(PAGE_W, 4.0), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.35, "wspace": 0.12})
    for ax, organ in zip(axes.ravel(), ORGAN_ORDER):
        g = e[e.organ == organ]
        pts = g[(g.arm == "oof") & g.rule.str.startswith("PRISM P>")].sort_values("threshold")
        ax.axhline(g.pi_random.iloc[0], color=MUTED, lw=0.8, ls=(0, (3, 2)), label="Random-time PPV")
        ax.plot(pts.recall, pts.precision, color=OURS, marker="o", ms=3.2, mfc="white", mew=0.8,
                label="Ours at $P>0.3, 0.5, 0.7$")
        for _, r in pts.iterrows():
            ax.annotate(f"{r.threshold:g}", (r.recall, r.precision), xytext=(3, 3), textcoords="offset points",
                        fontsize=6.5, color=INK)
        s = g[(g.arm == "comparator") & (g.rule == "SOFA>=2")].iloc[0]
        ax.plot(s.recall, s.precision, "x", color=INK, ms=4.5, mew=1.1, ls="none", label="Total SOFA \u2265 2")
        ax.set_title(ORGAN_LABEL[organ]); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}"); ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
        ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for ax in axes[-1]:
        ax.set_xlabel("Stay-level sensitivity")
    for ax in axes[:, 0]:
        ax.set_ylabel("PPV")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.93))
    save(fig, "suppfig_thresholds")


COMPARATOR_LABEL = {"SOFA>=2": "Total SOFA \u2265 2", "qSOFA>=2": "qSOFA \u2265 2",
                    "subscore=1": "Organ sub-score = 1", "KDIGO creatinine": "KDIGO creatinine rise"}


def matched() -> None:
    e = _enrichment()
    m = e[(e.arm == "oof") & (e.rule == "PRISM (matched sensitivity)")]
    rows, ticks, y = [], [], 0.0
    for organ in ORGAN_ORDER:
        ticks.append((y, ORGAN_LABEL[organ], True)); y += 1
        for comp in COMPARATOR_LABEL:
            r = m[(m.organ == organ) & (m.comparator == comp)]
            if r.empty:
                continue
            rows.append((y, r.iloc[0])); ticks.append((y, COMPARATOR_LABEL[comp], False)); y += 1
        y += 0.4
    fig, ax = plt.subplots(figsize=(4.6, 0.17 * y + 0.6))
    ax.axvline(1, color=INK, lw=0.6)
    for yy, r in rows:
        ax.plot([r.fold_lo, r.fold_hi], [yy, yy], color=OURS, lw=1.0, solid_capstyle="butt")
        ax.plot(r.fold, yy, "o", color=OURS, ms=3.2, mfc="white", mew=0.8)
        ax.text(1.02, yy, f"{r.fold:.2f}", transform=ax.get_yaxis_transform(), va="center", fontsize=6.5)
    hi = max(r.fold_hi for _, r in rows)
    ax.set_xscale("log"); ax.set_xlim(0.8, max(3.0, hi * 1.25)); ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_yticks([t[0] for t in ticks]); ax.set_yticklabels([t[1] for t in ticks], fontsize=6.5)
    for lab, (_, _, head) in zip(ax.get_yticklabels(), ticks):
        if head:
            lab.set_fontweight("bold"); lab.set_fontsize(7)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_ylim(y - 0.4, -0.8)
    ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel("Fold change in PPV, ours over rule, at matched sensitivity (95% CI)")
    ax.text(1.02, -0.8, "Fold", transform=ax.get_yaxis_transform(), va="bottom", fontsize=7, fontweight="bold")
    save(fig, "suppfig_matched")


# --- Fig. S4: benchmark heat map -------------------------------------------------------------------
HEAT_ROWS = [("prism", "Ours (LightGBM)"), ("prism249_lr", "LR, our features$^\\ddagger$"),
             ("medstab_official", "MEDS-Tab$^\\dagger$"), ("ethos", "ETHOS"), ("genhpf", "GenHPF"),
             ("cehrbert", "CEHR-BERT"), ("cehrgpt", "CEHR-GPT"), ("delphi", "Delphi-2M"),
             ("bag_of_codes", "Bag-of-codes$^\\dagger$"), ("lab_baseline", "Single-measure$^\\S$"),
             ("prism_full_bench", "Ours, full grid$^\\P$")]
REFERENCE = "prism_full_bench"


def fm_benchmark(genhpf_metrics: Path | None) -> None:
    m = pd.read_csv(RESULTS / "fixes3_benchmark_metrics.csv")
    if genhpf_metrics is None:
        print("fm_benchmark: no --genhpf-metrics given; the GenHPF row is the superseded supervised run "
              "and does not match the manuscript")
    else:
        g = pd.read_csv(genhpf_metrics)
        g = g[g.model.isin(["genhpf", "genhpf_simclr"])].assign(model="genhpf")
        m = pd.concat([m[m.model != "genhpf"], g[m.columns.intersection(g.columns)]], ignore_index=True)
    cols = ORGAN_ORDER + ["mean"]
    cmap = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#9cc3ec", "#2a78d6", "#0c3a78"])
    fig, axes = plt.subplots(3, 2, figsize=(PAGE_W, 7.4), gridspec_kw={"hspace": 0.22, "wspace": 0.05})
    for i, site in enumerate(SITE_STYLE):
        for j, h in enumerate(["6h", "24h"]):
            ax = axes[i, j]
            d = m[(m.site == site) & (m.horizon == h)].pivot_table(index="model", columns="organ", values="auroc")
            d["mean"] = d[ORGAN_ORDER].mean(axis=1)
            d = d.reindex([k for k, _ in HEAT_ROWS])[cols]
            v = d.to_numpy(float)
            ax.imshow(v, cmap=cmap, vmin=0.45, vmax=1.0, aspect="auto")
            comp = d.drop(index=REFERENCE).round(3)
            for r, (key, _) in enumerate(HEAT_ROWS):
                for c, col in enumerate(cols):
                    x = v[r, c]
                    if np.isnan(x):
                        continue
                    best = key != REFERENCE and comp[col].max() == round(x, 3)
                    ax.text(c, r, f"{x:.3f}".lstrip("0"), ha="center", va="center", fontsize=6,
                            color="white" if x > 0.8 else INK, fontweight="bold" if best else "normal",
                            fontstyle="italic" if key == REFERENCE else "normal")
                    if best:
                        ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec=INK, lw=0.9))
            ax.axvline(len(ORGAN_ORDER) - 0.5, color="white", lw=2.5)
            ax.axhline(len(HEAT_ROWS) - 1.5, color="white", lw=2.5)
            ax.set_title(f"{SITE_NAME[site]}, {h[:-1]} h")
            ax.set_xticks(range(len(cols)))
            ax.set_xticklabels([ORGAN_SHORT.get(c, "Mean") for c in cols] if i == 2 else [], fontsize=6.5)
            ax.set_yticks(range(len(HEAT_ROWS)))
            ax.set_yticklabels([lab for _, lab in HEAT_ROWS] if j == 0 else [], fontsize=6.5)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
    save(fig, "suppfig_fm_benchmark")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("figs", nargs="*", choices=["censoring", "thresholds", "matched", "fm_benchmark"])
    ap.add_argument("--genhpf-metrics", type=Path, default=None,
                    help="metrics CSV holding the SimCLR GenHPF rows (columns as fixes3_benchmark_metrics.csv)")
    a = ap.parse_args()
    todo = a.figs or ["censoring", "thresholds", "matched", "fm_benchmark"]
    enrich_ok = (BENCH_ROOT / "results" / "enrichment_framec_v2.csv").exists()
    for f in todo:
        if f in ("thresholds", "matched") and not enrich_ok:
            print(f"{f}: skipped, {BENCH_ROOT / 'results' / 'enrichment_framec_v2.csv'} not found")
            continue
        fm_benchmark(a.genhpf_metrics) if f == "fm_benchmark" else globals()[f]()
