#!/usr/bin/env python
"""Fig. 1: overview schematic (no data are read; the patient and its forecast are illustrative).

(a) One stay on one time axis, in hours relative to the prediction time t_k. Left of t_k: the inputs
    recorded so far (vital signs, laboratory values, organ support), summarized at the 6-hour grid
    points. Right of t_k: the forecast of the 72 classifiers, one row per organ and one column per
    horizon h, the column for h ending at t_k + h. The outlined cells are the horizons whose label is
    positive for this stay, given the onset marked on the axis.
(b) Development at MGB and external validation at MIMIC-IV and eICU-CRD without refitting
    (analysis-cohort ICU stays, Table S1).
(c) Prognostic enrichment: the enrollment rule sorts enrollable patients into four outcomes, two of
    which are the failure modes the model is meant to reduce.

Out: PAPER_FIGS/fig1_overview.pdf
Run: python fig_overview.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from figstyle import GRID, INK, MUTED, ORGAN_LABEL, ORGAN_ORDER, PAGE_W, SITE_NAME, SITE_STYLE, save

W, H = 182.0, 101.5                       # drawing units: millimetres at print size (7.16 in wide)
TARGET = "#b8322a"                        # patients who reach the endpoint
NONTARGET = "#bdbdbd"
RULE = "#d4d4d4"                          # panel separators
RISK = LinearSegmentedColormap.from_list("risk", ["#fdf1ee", "#f6c3b7", "#e4806d", "#c0392b", "#7f1610"])
FS, FS_S, FS_T = 7.0, 6.2, 8.0            # body, small and panel-title font sizes (pt)

# Shared time axis of panel (a): t = -42 h at XL, t_k at X0, t = +72 h at XR.
XL, XR, T_PAST, T_FUT = 31.0, 178.0, 42, 72
S = (XR - XL) / (T_PAST + T_FUT)
X0 = XL + T_PAST * S


def tx(h: float) -> float:
    return X0 + h * S


# --- primitives ----------------------------------------------------------------------------------
def box(ax, x, y, w, h, fc="white", ec=INK, lw=0.6, r=1.0, z=2, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z, **kw))


def arrow(ax, p, q, lw=0.7, color=INK, ms=6, z=3, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, zorder=z,
                                 shrinkA=0, shrinkB=0, **kw))


def person(ax, x, y, s=1.0, color=INK, z=4):
    """Person glyph standing on (x, y), about 3.3*s high and 1.7*s wide."""
    ax.add_patch(Circle((x, y + 2.55 * s), 0.62 * s, fc=color, ec="none", zorder=z))
    ax.add_patch(FancyBboxPatch((x - 0.85 * s, y), 1.7 * s, 1.75 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.6 * s}", fc=color, ec="none", zorder=z))


def title(ax, x, y, label, text):
    ax.text(x, y, label, fontweight="bold", fontsize=FS_T + 0.5, va="top")
    ax.text(x + 5.2, y, text, fontweight="bold", fontsize=FS_T, va="top")


# --- panel (a) ------------------------------------------------------------------------------------
def panel_a(ax):
    title(ax, 0.5, 99.5, "(a)", "Forecasting new organ dysfunction at the prediction time")
    rng = np.random.default_rng(3)
    t_axis = 51.0

    # grid points every 6 h before t_k, and t_k itself
    for h in range(-T_PAST, 1, 6):
        ax.plot([tx(h)] * 2, [74.8, 92.5], color=GRID, lw=0.5, zorder=0)
    ax.plot([X0, X0], [t_axis, 93.5], color=INK, lw=0.9, zorder=3)
    ax.text(X0, 94.0, "$t_k$", fontsize=FS + 1, ha="center", va="bottom")
    ax.text(X0 - 2.0, 94.4, "recorded", fontsize=FS_S, ha="right", va="bottom", color=MUTED, style="italic")
    ax.text(X0 + 2.0, 94.4, "forecast", fontsize=FS_S, ha="left", va="bottom", color=MUTED, style="italic")

    # inputs recorded up to t_k
    tracks = [("Vital signs", 89.5), ("Laboratory values", 83.0), ("Organ support", 77.0)]
    for lab, y in tracks:
        ax.text(XL - 2.0, y, lab, fontsize=FS, ha="right", va="center")
        ax.plot([tx(-T_PAST), X0], [y - 2.2] * 2, color=GRID, lw=0.5, zorder=1)
    t = np.linspace(-T_PAST, 0, 400)                                   # heart rate drifting up
    hr = 89.5 - 0.4 + 1.2 * np.sin(t / 2.3) * 0.5 + 0.035 * (t + T_PAST) + rng.normal(0, 0.18, t.size)
    ax.plot(tx(t), hr - 1.2, color=INK, lw=0.6, zorder=2)
    tl = np.array([-39, -31, -22, -17, -11, -5, -2])                    # sparse, irregular labs
    vl = 83.0 - 1.6 + np.array([0.2, 0.5, 0.9, 1.4, 2.0, 2.6, 3.0])
    ax.plot(tx(tl), vl, color=MUTED, lw=0.5, ls=(0, (1.5, 1.2)), zorder=2)
    ax.plot(tx(tl), vl, "o", ms=2.6, mfc="white", mec=INK, mew=0.6, zorder=3)
    for a, b, yy in ((-14, 0, 77.0 - 0.4), (-36, -26, 77.0 - 0.4)):    # infusion intervals
        ax.add_patch(Rectangle((tx(a), yy - 0.9), (b - a) * S, 1.8, fc=INK, ec="none", zorder=2))

    # model
    bx, by, bw, bh = X0 + 8.0, 76.0, 54.0, 16.0
    arrow(ax, (X0 + 0.6, 83.0), (bx - 0.2, 83.0))
    box(ax, bx, by, bw, bh, fc="white", ec=INK, lw=0.7, r=1.2)
    ax.text(bx + bw / 2, by + bh - 4.0, "72 gradient-boosted classifiers", fontsize=FS + 0.3, ha="center",
            va="center", fontweight="bold")
    ax.text(bx + bw / 2, by + 5.4, "228 features at each 6-hour grid point\n6 organ systems × 12 horizons (6–72 h)",
            fontsize=FS_S, ha="center", va="center", linespacing=1.35)

    # forecast heat map, column h spanning (t_k + h - 6, t_k + h]
    top, rowh = 71.5, 2.45
    onset = 33.0                                                       # this stay's cardiovascular onset
    base = {"renal": 0.10, "coag": 0.05, "liver": 0.03, "cns": 0.18, "cardio": 0.30, "resp": 0.16}
    slope = {"renal": 0.020, "coag": 0.012, "liver": 0.010, "cns": 0.028, "cardio": 0.058, "resp": 0.030}
    arrow(ax, (bx + bw / 2, by - 0.2), (bx + bw / 2, top + 0.6))
    for r, organ in enumerate(ORGAN_ORDER):
        y = top - (r + 1) * rowh
        for c in range(12):
            v = np.clip(base[organ] + slope[organ] * c + rng.normal(0, 0.015), 0, 0.97)
            ax.add_patch(Rectangle((tx(6 * c), y), 6 * S, rowh, fc=RISK(v), ec="white", lw=0.5, zorder=2))
        ax.text(X0 - 1.5, y + rowh / 2, ORGAN_LABEL[organ], fontsize=FS_S, ha="right", va="center")
    r_cv = ORGAN_ORDER.index("cardio")
    first = int(np.ceil(onset / 6))                                    # first horizon that covers the onset
    y_cv = top - (r_cv + 1) * rowh
    ax.add_patch(Rectangle((tx(6 * (first - 1)), y_cv), (12 - first + 1) * 6 * S, rowh, fc="none", ec=INK,
                           lw=0.9, zorder=4))
    # onset on the axis, linked to the outlined cells
    ax.plot([tx(onset)] * 2, [t_axis + 0.9, y_cv], color=TARGET, lw=0.6, ls=(0, (2, 1.4)), zorder=3)
    ax.add_patch(Polygon([(tx(onset) - 1.1, t_axis + 2.2), (tx(onset) + 1.1, t_axis + 2.2), (tx(onset), t_axis + 0.4)],
                         closed=True, fc=TARGET, ec="none", zorder=5))
    ax.text(tx(onset) + 1.6, t_axis + 1.5, "cardiovascular onset", fontsize=FS_S, color=TARGET, va="center")

    # colour key and cell legend, right of the model box
    kx, ky = XR - 30.0, 86.5
    ax.text(kx, ky + 3.4, "Forecast risk", fontsize=FS_S, va="bottom")
    n = 40
    for i in range(n):
        ax.add_patch(Rectangle((kx + i * 30.0 / n, ky), 30.0 / n, 2.2, fc=RISK(i / (n - 1)), ec="none", zorder=2))
    ax.text(kx, ky - 0.6, "0", fontsize=FS_S - 0.4, ha="center", va="top")
    ax.text(kx + 30.0, ky - 0.6, "1", fontsize=FS_S - 0.4, ha="center", va="top")
    ax.add_patch(Rectangle((kx, 77.0), 4.0, 2.2, fc="white", ec=INK, lw=0.9, zorder=2))
    ax.text(kx + 5.5, 78.1, "positive label", fontsize=FS_S, va="center")

    # time axis
    ax.plot([XL, XR], [t_axis, t_axis], color=INK, lw=0.6, zorder=2)
    for h in range(-36, T_FUT + 1, 12):
        ax.plot([tx(h)] * 2, [t_axis, t_axis - 0.9], color=INK, lw=0.6)
        ax.text(tx(h), t_axis - 1.6, f"{h:+d}" if h else "0", fontsize=FS_S, ha="center", va="top")
    ax.text((XL + XR) / 2, t_axis - 5.6, "Hours relative to the prediction time $t_k$", fontsize=FS,
            ha="center", va="top")


# --- panel (b) ------------------------------------------------------------------------------------
def site_box(ax, x, y, w, h, site, lines):
    box(ax, x, y, w, h, fc="white", ec=GRID, lw=0.7, r=1.0)
    ax.add_patch(Rectangle((x, y + 0.6), 1.4, h - 1.2, fc=SITE_STYLE[site][0], ec="none", zorder=3))
    ax.text(x + 3.6, y + h - 3.0, SITE_NAME[site], fontsize=FS + 0.3, fontweight="bold", va="center")
    for i, s in enumerate(lines):
        ax.text(x + 3.6, y + h - 7.3 - 3.8 * i, s, fontsize=FS_S, va="center")


def panel_b(ax):
    title(ax, 0.5, 40.6, "(b)", "Development and external validation")
    site_box(ax, 1.0, 12.5, 28.0, 15.0, "mgb", ["87,818 ICU stays", "development"])
    ex = 40.0
    site_box(ax, ex, 21.0, 28.0, 15.0, "mimic", ["92,907 ICU stays", "external validation"])
    site_box(ax, ex, 3.0, 28.0, 15.0, "eicu", ["182,161 ICU stays", "external validation"])
    jx = 34.0
    ax.plot([29.3, jx], [20.0, 20.0], color=INK, lw=0.7, zorder=3)
    ax.plot([jx, jx], [10.5, 28.5], color=INK, lw=0.7, zorder=3)
    for y in (28.5, 10.5):
        arrow(ax, (jx, y), (ex - 0.4, y))
    ax.text(15.0, 8.5, "fitted once; applied\nunchanged, without\nrefitting or recalibration", fontsize=FS_S,
            ha="center", va="top", color=MUTED, style="italic", linespacing=1.2)


# --- panel (c) ------------------------------------------------------------------------------------
def panel_c(ax):
    x0 = 75.0
    title(ax, x0 + 0.5, 40.6, "(c)", "Prognostic enrichment of trial enrollment")
    # legend
    person(ax, x0 + 2.0, 33.0, s=0.75, color=TARGET)
    ax.text(x0 + 3.6, 34.2, "will reach the endpoint", fontsize=FS_S, va="center")
    person(ax, x0 + 34.0, 33.0, s=0.75, color=NONTARGET)
    ax.text(x0 + 35.6, 34.2, "will not", fontsize=FS_S, va="center")

    # enrollable pool
    pool = [[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0]]
    px, py, pw, ph = x0 + 1.0, 3.5, 24.0, 25.0
    box(ax, px, py, pw, ph, fc="white", ec=GRID, lw=0.7, r=1.0)
    for i, row in enumerate(pool):
        for j, v in enumerate(row):
            person(ax, px + 4.6 + j * 5.0, py + 15.0 - i * 5.6, s=0.95, color=TARGET if v else NONTARGET)
    ax.text(px + pw / 2, py + ph - 3.2, "Enrollable patients", fontsize=FS, ha="center", va="center")
    arrow(ax, (px + pw + 0.6, py + ph / 2 - 1.0), (x0 + 37.4, py + ph / 2 - 1.0))
    ax.text(px + pw + 6.2, py + ph / 2 + 0.8, "enrollment\nrule", fontsize=FS_S, ha="center", va="bottom",
            color=MUTED, style="italic", linespacing=1.1)

    # 2 x 2 outcome table: rows = will / will not reach the endpoint, columns = enrolled / not enrolled
    mx, my, cw, chh = x0 + 38.0, 2.0, 34.0, 12.4
    ax.text(mx + cw / 2, my + 2 * chh + 1.4, "Enrolled", fontsize=FS, ha="center", va="bottom", fontweight="bold")
    ax.text(mx + 1.5 * cw, my + 2 * chh + 1.4, "Not enrolled", fontsize=FS, ha="center", va="bottom",
            fontweight="bold")
    cells = [  # (col, row from top, label, failure?, colour, n)
        (0, 0, "Correctly enrolled", False, TARGET, 2), (1, 0, "Missed enrollment", True, TARGET, 1),
        (0, 1, "Cohort dilution", True, NONTARGET, 2), (1, 1, "Correctly excluded", False, NONTARGET, 3)]
    for col, row, lab, fail, colour, n in cells:
        x, y = mx + col * cw, my + (1 - row) * chh
        box(ax, x + 0.5, y + 0.5, cw - 1.0, chh - 1.0, fc="#fbeeec" if fail else "white",
            ec=TARGET if fail else GRID, lw=0.9 if fail else 0.7, r=0.9)
        for k in range(n):
            person(ax, x + 3.6 + k * 3.4, y + chh / 2 - 1.6, s=0.9, color=colour)
        ax.text(x + 14.0, y + chh / 2, lab.replace(" ", "\n", 1), fontsize=FS_S + 0.3, ha="left", va="center",
                color=TARGET if fail else INK, fontweight="bold" if fail else "normal", linespacing=1.15)


def main() -> None:
    fig = plt.figure(figsize=(PAGE_W, PAGE_W * H / W))
    # panel (a) is drawn in y = 41..100, panels (b) and (c) in y = 0..42.5; stacked, same scale
    ax_a = fig.add_axes([0, 42.5 / H, 1, 59 / H]); ax_a.set_ylim(41, 100)
    ax = fig.add_axes([0, 0, 1, 42.5 / H]); ax.set_ylim(0, 42.5)
    for a in (ax_a, ax):
        a.set_xlim(0, W); a.set_aspect("equal"); a.axis("off")
    panel_a(ax_a); panel_b(ax); panel_c(ax)
    ax.plot([0, W], [42.3, 42.3], color=RULE, lw=0.6)                 # separators
    ax.plot([72.5, 72.5], [1.0, 40.6], color=RULE, lw=0.6)
    save(fig, "fig1_overview")


if __name__ == "__main__":
    main()
