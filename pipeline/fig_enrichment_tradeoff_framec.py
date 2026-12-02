#!/usr/bin/env python
"""Figure: stay-level PPV against sensitivity per organ at MGB, Frame C.

Every point is computed by enrichment_framec.py's own stay_table() / summarise(), so the marked
operating points are the rows of enrichment_framec_thresholds.csv and enrichment_framec_matched.csv
and the curve is the same rule swept over the threshold.

Form: six small multiples (one per organ). The job is a trade-off between two rates of one rule,
so it is a curve with marked operating points; the comparator rules are single points because
they have no threshold to sweep. The y-axes are NOT shared: base event rates run from 4% to 53%,
and a shared scale would flatten the low-prevalence organs where the result is. Each panel draws
its own base rate so the scale is still anchored. Number needed to screen is 1/PPV, the same
quantity on the same axis, so it is annotated on the marked points rather than given a second scale.

Out: paper/figs/enrichment_tradeoff.pdf (+ .png)
     BENCH_ROOT/results/enrichment_framec_curve.csv   the swept curve, per organ
Run: conda run -n bench python fig_enrichment_tradeoff_framec.py [--site mgb] [--model prism]
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import BENCH_ROOT, ORGANS
import polars as pl
from enrichment_framec import load, calibrate, onset_k, stay_table, summarise, THRESHOLDS
from enrichment_framec_v2 import prism_curve, match
from fig_horizon_curves_framec import PAPER_FIGS, ORGAN_LABEL    # also applies the shared rcParams

BLUE, ORANGE, AQUA, INK = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"   # categorical slots 1-3
VIOLET, ROSE = "#7a5cc7", "#c7447a"                                      # slots 4-5: organ-specific comparators
HORIZON = 24


def main(site: str, model: str) -> None:
    assert site == "mgb", "external sites need the transported calibrator; see enrichment_framec.run"
    aux = pl.read_parquet(BENCH_ROOT / "sofa" / site / "aux_flags.parquet").select("stay_id", "k", "kdigo").to_pandas()
    d = load(site, model, HORIZON).merge(aux, on=["stay_id", "k"], how="left")
    curve, marks = [], []
    for organ in ORGANS:
        y_col, p_col = f"y_{organ}_{HORIZON}h", f"p_{organ}_{HORIZON}h"
        sub = d[d[y_col].notna() & d[p_col].notna()].copy().rename(columns={y_col: "y"})
        sub["y"] = sub["y"].astype(int)
        onset = onset_k(d, organ)
        p = calibrate(sub[p_col].to_numpy(float), sub["y"].to_numpy(), sub["fold"].to_numpy())
        for thr in np.unique(np.concatenate([np.quantile(p, np.linspace(0, 1, 81)), THRESHOLDS])):
            r = summarise(stay_table(sub, p >= thr, onset))
            if r["n_flagged"] >= 20:                     # PPV on a handful of stays is noise
                curve.append(dict(organ=organ, threshold=float(thr), **r))
        pi = float(sub.groupby("stay_id")["y"].mean().mean())      # random-time enrollment PPV (Eq. enrichment)
        rules = [("SOFA", sub["sofa_total"].fillna(0).to_numpy() >= 2), ("qSOFA", sub["qsofa"].fillna(0).to_numpy() >= 2),
                 ("subscore", sub[f"sofa_{organ}"].to_numpy() == 1)]
        if organ == "renal":
            rules.append(("KDIGO", sub["kdigo"].fillna(False).to_numpy(bool)))
        for name, flag in rules:
            marks.append(dict(organ=organ, rule=name, pi=pi, **summarise(stay_table(sub, flag, onset))))
        # The matched operating point of Table fc_enrich_matched, found by the same exhaustive scan.
        sofa = next(m for m in marks if m["organ"] == organ and m["rule"] == "SOFA")
        thr = match(prism_curve(sub, p, onset), sofa)[0][1]
        marks.append(dict(organ=organ, rule="PRISM matched", threshold=thr, pi=pi,
                          **summarise(stay_table(sub, p >= thr, onset))))
    cv, mk = pd.DataFrame(curve), pd.DataFrame(marks)
    cv.to_csv(BENCH_ROOT / "results" / "enrichment_framec_curve.csv", index=False, float_format="%.6f")

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.3), sharex=True)
    for ax, organ in zip(axes.ravel(), ORGANS):
        # Threshold order, not sensitivity order: stay-level sensitivity is not monotone in the
        # threshold (a low threshold enrols a stay early, and an early wrong call is a miss), so
        # sorting by sensitivity would draw a zigzag through points that are not neighbours.
        c = cv[cv.organ == organ].sort_values("threshold", ascending=False)
        base = float(mk[mk.organ == organ].pi.iloc[0])
        ax.axhline(base, color=INK, linewidth=0.6, linestyle=(0, (4, 3)), zorder=1)
        ax.plot(c.recall, c.precision, color=BLUE, zorder=2, label=r"PRISM, threshold swept")
        top = min(max(c.precision.max(), base) * 1.18, 1.02)
        for t in THRESHOLDS:
            r = c[np.isclose(c.threshold, t)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.plot(r.recall, r.precision, "o", color=BLUE, markeredgecolor="white", markeredgewidth=0.7,
                    markersize=4.5, zorder=4, label="PRISM at P > 0.3, 0.5, 0.7" if t == THRESHOLDS[0] else None)
            ax.annotate(f"{t:.1f}", (r.recall, r.precision), xytext=(0, 5), textcoords="offset points",
                        ha="center", fontsize=6.5, color=INK)
        for rule, colour, marker, lab in (("SOFA", ORANGE, "s", "SOFA \u2265 2"), ("qSOFA", AQUA, "^", "qSOFA \u2265 2"),
                                          ("subscore", VIOLET, "P", "Organ sub-score = 1"), ("KDIGO", ROSE, "X", "KDIGO creatinine")):
            r = mk[(mk.organ == organ) & (mk.rule == rule)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.plot(r.recall, r.precision, marker, color=colour, markeredgecolor="white", markeredgewidth=0.7,
                    markersize=5.5, linestyle="none", zorder=5, label=lab)
        # Number needed to screen at the two points the text compares, joined by a thin rule.
        so = mk[(mk.organ == organ) & (mk.rule == "SOFA")].iloc[0]
        m = mk[(mk.organ == organ) & (mk.rule == "PRISM matched")].iloc[0]
        ax.plot([so.recall, m.recall], [so.precision, m.precision], color=INK, linewidth=0.5, zorder=1)
        ax.plot(m.recall, m.precision, "D", color="white", markeredgecolor=BLUE, markeredgewidth=1.0,
                markersize=4.5, linestyle="none", zorder=6, label="PRISM at SOFA-matched sensitivity")
        kw = dict(textcoords="offset points", fontsize=6.5, color=INK)
        ax.annotate(f"NNS {1/m.precision:.1f}", (m.recall, m.precision), xytext=(7, 5), ha="left", **kw)
        if so.precision < 0.15 * top:                      # too close to the axis to label underneath
            ax.annotate(f"NNS {1/so.precision:.1f}", (so.recall, so.precision), xytext=(7, -1), ha="left", **kw)
        else:
            ax.annotate(f"NNS {1/so.precision:.1f}", (so.recall, so.precision), xytext=(0, -11), ha="center", **kw)
        ax.set_title(f"{ORGAN_LABEL[organ]} (random-time PPV {base*100:.0f}%)", pad=3)
        ax.set_xlim(0, 1); ax.set_ylim(0, top)
        ax.grid(True, linewidth=0.35, alpha=0.5); ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[1, :]:
        ax.set_xlabel("Sensitivity (stay level)")
    for ax in axes[:, 0]:
        ax.set_ylabel("PPV (stay level)")
    seen = {}
    for ax in axes.ravel():                                  # the KDIGO marker exists in one panel only
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    handles, labels = list(seen.values()), list(seen)
    fig.legend(handles, labels, loc="lower center", ncol=4, columnspacing=1.2, handletextpad=0.4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(PAPER_FIGS / f"enrichment_tradeoff.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {PAPER_FIGS/'enrichment_tradeoff.pdf'}")
    pd.set_option("display.width", 200)
    print(mk[["organ", "rule", "threshold", "n_flagged", "precision", "recall", "nns"]].round(4).to_string(index=False))
    print(cv[np.isin(cv.threshold.round(6), THRESHOLDS)][["organ", "threshold", "n_flagged", "precision", "recall"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="mgb")
    ap.add_argument("--model", default="prism")
    a = ap.parse_args()
    main(a.site, a.model)
