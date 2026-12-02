#!/usr/bin/env python
"""Fig. 1: overview schematic (no data are read; the heat map is illustrative).

(a) Forecasting at the enrollment decision: inputs recorded up to the prediction time t_k feed 72
    classifiers whose forecasts (6 organs x 12 horizons) are drawn on the same time axis as the
    patient's stay, so the horizons line up with Days 1-3 after t_k.
(b) Development at MGB and external validation at MIMIC-IV and eICU-CRD without retraining.
(c) The trial enrollment funnel and its two failure modes, which prognostic enrichment targets.

Out: PAPER_FIGS/fig1_overview.pdf
Run: python fig_overview.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from figstyle import GRID, INK, MUTED, ORGAN_LABEL, ORGAN_ORDER, PAGE_W, SITE_STYLE, save

W, H = 100.0, 56.0
TARGET = "#c0392b"          # patients who reach the endpoint; also the high end of the risk scale
NONTARGET = "#b9b9b9"
PANEL_BG = "#f6f7f9"
RISK = LinearSegmentedColormap.from_list("risk", ["#fbf3f2", "#f0b8ae", "#d9604c", "#9e1f14"])


# --- primitives ----------------------------------------------------------------------------------
def box(ax, x, y, w, h, fc="white", ec=INK, lw=0.6, r=0.8, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z))


def arrow(ax, p, q, lw=0.8, color=INK, style="-|>", ms=6, z=3, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, zorder=z,
                                 shrinkA=0, shrinkB=0, **kw))


def person(ax, x, y, s=1.0, color=INK, z=4):
    """A person glyph standing on (x, y), about 3.2*s high."""
    ax.add_patch(Circle((x, y + 2.3 * s), 0.55 * s, fc=color, ec="none", zorder=z))
    ax.add_patch(FancyBboxPatch((x - 0.8 * s, y), 1.6 * s, 1.75 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.55 * s}", fc=color, ec="none", zorder=z))


def hospital(ax, x, y, color, s=1.0):
    """A hospital glyph centred on x, standing on y, about 6*s wide."""
    w, h = 6.0 * s, 4.2 * s
    ax.add_patch(Rectangle((x - w / 2, y), w, h, fc=color, ec="none", zorder=3))
    ax.add_patch(Rectangle((x - w / 2 - 0.3 * s, y + h), w + 0.6 * s, 0.55 * s, fc=INK, ec="none", zorder=3))
    for i in range(4):
        for j in range(2):
            ax.add_patch(Rectangle((x - w / 2 + 0.55 * s + i * 1.35 * s, y + 1.6 * s + j * 1.2 * s), 0.7 * s, 0.6 * s,
                                   fc="white", ec="none", zorder=4))
    ax.add_patch(Rectangle((x - 0.45 * s, y), 0.9 * s, 1.2 * s, fc="white", ec="none", zorder=4))
    cx, cy = x, y + h + 1.45 * s                                       # cross on the roof
    ax.add_patch(Rectangle((cx - 0.75 * s, cy - 0.25 * s), 1.5 * s, 0.5 * s, fc=TARGET, ec="none", zorder=4))
    ax.add_patch(Rectangle((cx - 0.25 * s, cy - 0.75 * s), 0.5 * s, 1.5 * s, fc=TARGET, ec="none", zorder=4))


def title(ax, x, y, label, text):
    ax.text(x, y, label, fontweight="bold", fontsize=8.5, va="top")
    ax.text(x + 3.0, y, text, fontweight="bold", fontsize=8, va="top")


# --- panel (a) ------------------------------------------------------------------------------------
def panel_a(ax):
    box(ax, 0, 22.5, 66.5, 33.5, fc=PANEL_BG, ec="none", r=1.2, z=0)
    title(ax, 1.0, 55.0, "(a)", "Forecasting organ dysfunction at the enrollment decision")

    # time axis: t_k at X0, 72 h after it at X1 (heat-map columns are 6..72 h)
    X0, X1 = 40.5, 64.5
    cell = (X1 - X0) / 12

    # inputs and model, left of t_k (data recorded up to t_k)
    chips = [("Vital signs", "#5b8fd9"), ("Laboratory values", "#8a6cc4"), ("Organ support", "#3e9e7d")]
    for i, (lab, c) in enumerate(chips):
        y = 45.5 - i * 4.0
        box(ax, 1.5, y, 13.4, 3.0, fc="white", ec=GRID, lw=0.6, r=0.6)
        ax.add_patch(Circle((3.2, y + 1.5), 0.75, fc=c, ec="none", zorder=3))
        ax.text(4.6, y + 1.5, lab, fontsize=6.8, va="center")
    ax.text(8.2, 35.6, "228 features, every 6 h", fontsize=6.3, ha="center", va="center", color=MUTED,
            style="italic")
    arrow(ax, (15.1, 42.5), (16.9, 42.5))
    box(ax, 17.1, 37.5, 12.4, 10.0, fc="white", ec=INK, lw=0.7, r=0.8)
    for k, dx in enumerate((-2.6, 0, 2.6)):                           # three small trees
        tx, ty = 23.3 + dx, 44.6
        ax.plot([tx, tx - 0.9, tx, tx + 0.9, tx], [ty, ty - 1.4, ty, ty - 1.4, ty], color=INK, lw=0.5, zorder=3)
        for px in (tx - 0.9, tx + 0.9):
            ax.add_patch(Circle((px, ty - 1.6), 0.35, fc=TARGET if (k + int(px > tx)) % 2 else MUTED,
                                ec="none", zorder=4))
        ax.add_patch(Circle((tx, ty + 0.2), 0.35, fc=INK, ec="none", zorder=4))
    ax.text(23.3, 40.4, "72 classifiers", fontsize=6.8, ha="center", va="center", fontweight="bold")
    ax.text(23.3, 38.6, "6 organs × 12 horizons", fontsize=6.2, ha="center", va="center")
    arrow(ax, (29.8, 42.5), (32.2, 42.5))

    # forecast heat map, drawn on the time axis
    rng = np.random.default_rng(7)
    base = {"renal": 0.15, "coag": 0.08, "liver": 0.05, "cns": 0.35, "cardio": 0.55, "resp": 0.25}
    top, rowh = 50.5, 2.15
    for r, organ in enumerate(ORGAN_ORDER):
        y = top - (r + 1) * rowh
        for c in range(12):
            v = np.clip(base[organ] + 0.045 * c + rng.normal(0, 0.04), 0, 1)
            ax.add_patch(Rectangle((X0 + c * cell, y), cell, rowh, fc=RISK(v), ec="white", lw=0.4, zorder=2))
        ax.text(X0 - 0.6, y + rowh / 2, ORGAN_LABEL[organ], fontsize=5.8, ha="right", va="center")
    ax.text(X0, top + 0.9, "Forecast risk of new dysfunction", fontsize=6.8, ha="left", va="bottom")
    # colour key
    for i in range(20):
        ax.add_patch(Rectangle((X1 - 8.0 + i * 0.4, top - 6 * rowh - 4.4), 0.4, 0.9, fc=RISK(i / 19), ec="none", zorder=2))
    ax.text(X1 - 8.4, top - 6 * rowh - 3.95, "Low", fontsize=5.6, ha="right", va="center")
    ax.text(X1 + 0.4, top - 6 * rowh - 3.95, "High", fontsize=5.6, ha="left", va="center")

    # patient timeline
    ty = 29.5
    arrow(ax, (1.5, ty), (X1 + 1.6, ty), lw=0.8)
    ax.add_patch(Rectangle((X0 - 8.0, ty - 1.3), 13.0, 2.6, fc="#d9d9d9", ec="none", zorder=1))
    ax.text(X0 - 1.5, ty - 2.3, "Enrollment window", fontsize=6.3, ha="center", va="top")
    ax.add_patch(Circle((3.0, ty), 0.7, fc="white", ec=INK, lw=0.7, zorder=4))
    ax.text(3.0, ty - 2.3, "ICU admission", fontsize=6.3, ha="left", va="top")
    ax.plot([X0, X0], [ty, top], color=INK, lw=0.6, ls=(0, (2, 1.5)), zorder=1)
    ax.add_patch(Circle((X0, ty), 0.8, fc=INK, ec="none", zorder=4))
    ax.text(X0 - 1.0, ty + 1.0, "$t_k$", fontsize=7.5, ha="right", va="bottom")
    for d in (1, 2, 3):
        x = X0 + d * 4 * cell
        ax.plot([x, x], [ty - 0.6, ty + 0.6], color=INK, lw=0.6, zorder=3)
        ax.text(x, ty - 2.3, f"Day {d}" if d < 3 else "Day 3", fontsize=6.3, ha="center", va="top")
        ax.text(x - cell / 2, top - 6 * rowh - 0.4, f"{24 * d}", fontsize=5.6, ha="center", va="top")
    ax.text(X0 + cell / 2, top - 6 * rowh - 0.4, "6", fontsize=5.6, ha="center", va="top")
    ax.text(X1 + 0.6, top - 6 * rowh - 0.4, "h", fontsize=5.6, ha="left", va="top")
    xo = X0 + 6.6 * cell
    ax.add_patch(Circle((xo, ty), 0.8, fc=TARGET, ec="none", zorder=4))
    ax.text(xo, ty + 1.3, "Onset", fontsize=6.3, ha="center", va="bottom", color=TARGET)
    ax.text(1.5, 32.2, "Data recorded up to $t_k$", fontsize=6.3, ha="left", va="bottom", color=MUTED, style="italic")


# --- panel (b) ------------------------------------------------------------------------------------
def panel_b(ax):
    box(ax, 68.0, 22.5, 32.0, 33.5, fc=PANEL_BG, ec="none", r=1.2, z=0)
    title(ax, 69.0, 55.0, "(b)", "Development and validation")
    cx = 84.0
    hospital(ax, cx, 44.0, SITE_STYLE["mgb"][0], s=0.95)
    ax.text(cx + 3.9, 46.2, "MGB", fontsize=7.2, fontweight="bold", va="center")
    ax.text(cx + 3.9, 44.4, "development", fontsize=6.2, va="center")
    arrow(ax, (cx, 43.4), (cx, 39.6))
    box(ax, cx - 7.0, 35.8, 14.0, 3.6, fc="white", ec=INK, lw=0.7, r=0.7)
    ax.text(cx, 37.6, "Fitted once at MGB", fontsize=6.6, ha="center", va="center")
    for x, site, name in ((cx - 8.0, "mimic", "MIMIC-IV"), (cx + 8.0, "eicu", "eICU-CRD")):
        arrow(ax, (cx + (x - cx) * 0.35, 35.6), (x, 32.6), connectionstyle="arc3,rad=0")
        hospital(ax, x, 26.6, SITE_STYLE[site][0], s=0.85)
        ax.text(x, 24.9, name, fontsize=7.0, fontweight="bold", ha="center", va="center")
    ax.text(cx, 33.6, "applied unchanged", fontsize=6.0, ha="center", va="center", color=MUTED, style="italic")


# --- panel (c) ------------------------------------------------------------------------------------
def panel_c(ax):
    box(ax, 0, 0, 100, 21.0, fc=PANEL_BG, ec="none", r=1.2, z=0)
    title(ax, 1.0, 20.0, "(c)", "Trial enrollment and its two failure modes")
    stages = [("Population", [1, 0, 0, 1, 0, 0, 1, 0, 0, 0]), ("Eligible", [1, 0, 1, 0, 0, 1, 0]),
              ("Enrollable", [1, 0, 1, 0, 1])]
    x, y0, bh = 1.5, 4.0, 9.5
    for k, (name, who) in enumerate(stages):
        bw = 1.9 * len(who) + 2.0
        box(ax, x, y0, bw, bh, fc="white", ec=GRID, lw=0.7, r=0.8)
        for i, t in enumerate(who):
            person(ax, x + 2.0 + i * 1.9, y0 + 4.2, s=0.62, color=TARGET if t else NONTARGET)
        ax.text(x + bw / 2, y0 + 2.0, name, fontsize=7, ha="center", va="center", fontweight="bold")
        x += bw
        if k < len(stages) - 1:
            arrow(ax, (x + 0.3, y0 + bh / 2), (x + 2.7, y0 + bh / 2))
        x += 3.0
    # enrollment decision -> three outcomes
    src = (x - 2.7, y0 + bh / 2)
    ox, ow, oh = x + 7.0, 17.0, 3.6
    rows = [("Target, enrolled", TARGET, None, 13.6), ("Target, not enrolled", TARGET, "Missed enrollment", 8.4),
            ("Nontarget, enrolled", NONTARGET, "Cohort dilution", 3.2)]
    xm = src[0] + 3.5
    ax.plot([src[0], xm], [src[1], src[1]], color=INK, lw=0.8, zorder=3)
    ax.plot([xm, xm], [rows[-1][3] + oh / 2, rows[0][3] + oh / 2], color=INK, lw=0.8, zorder=3)
    ax.text(xm, rows[0][3] + oh / 2 + 1.0, "Enrollment rule", fontsize=6.2, ha="center", va="bottom",
            color=MUTED, style="italic")
    for lab, c, fail, yy in rows:
        arrow(ax, (xm, yy + oh / 2), (ox - 0.3, yy + oh / 2))
        box(ax, ox, yy, ow, oh, fc="white", ec=TARGET if fail else GRID, lw=0.8 if fail else 0.7, r=0.6)
        person(ax, ox + 1.6, yy + 0.55, s=0.6, color=c)
        ax.text(ox + 3.0, yy + oh / 2, lab, fontsize=6.6, va="center")
        if fail:
            ax.plot([ox + ow + 0.4, ox + ow + 2.4], [yy + oh / 2] * 2, color=TARGET, lw=0.8)
            ax.text(ox + ow + 2.8, yy + oh / 2, fail, fontsize=7.0, va="center", color=TARGET, fontweight="bold")


def main() -> None:
    fig = plt.figure(figsize=(PAGE_W, PAGE_W * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
    panel_a(ax); panel_b(ax); panel_c(ax)
    save(fig, "fig1_overview")


if __name__ == "__main__":
    main()
