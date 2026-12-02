"""Shared style for every manuscript figure.

Importing this module applies the rcParams. The figure scripts take their colours, organ order and
labels from here, so the same quantity is drawn the same way in every figure:

  site      colour + line style + marker (SITE_STYLE), so identity survives greyscale printing
  horizon   a single-hue purple ramp, light (short) to dark (long), never a site colour
  organ     panel title, always in ORGAN_ORDER

Sizes follow IEEE: a single column is 3.5 in wide and a two-column figure 7.16 in; text is set at
7-8 pt so that it matches the 8-pt caption after placement at 100%. Fonts are embedded as TrueType
(pdf.fonttype 42), which IEEE PDF eXpress accepts; Type 3 fonts are rejected.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAPER_FIGS = Path(os.environ.get("PAPER_FIGS", Path(__file__).resolve().parents[1] / "paper" / "figs"))

COL_W = 3.5        # in, IEEE single column
PAGE_W = 7.16      # in, IEEE two-column (figure*)

ORGAN_ORDER = ["renal", "coag", "liver", "cns", "cardio", "resp"]   # laboratory-driven first
ORGAN_LABEL = {"resp": "Respiratory", "cardio": "Cardiovascular", "renal": "Renal",
               "liver": "Hepatic", "coag": "Coagulation", "cns": "Neurologic"}

SITE_NAME = {"mgb": "MGB", "mimic": "MIMIC-IV", "eicu": "eICU-CRD"}
# (colour, line style, marker); markers are drawn open (white face).
SITE_STYLE = {"mgb": ("#2a78d6", "-", "o"), "mimic": ("#e8622c", "--", "s"),
              "eicu": ("#159a6c", ":", "^")}

HORIZON_COLOR = {6: "#a58fdc", 24: "#6a44bd", 72: "#2e1366"}         # light -> dark
INK = "#262626"
MUTED = "#8c8c8c"
GRID = "#e3e3e3"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "TeX Gyre Termes", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlepad": 3,
    "lines.linewidth": 1.1, "lines.markersize": 3.0,
    "legend.frameon": False, "legend.handlelength": 2.4, "legend.columnspacing": 1.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def panel_label(fig, ax, text: str, dx: float = -0.02, dy: float = 0.012) -> None:
    """Bold (a), (b), ... at the top-left corner of ``ax``'s row, in figure coordinates."""
    bb = ax.get_position()
    fig.text(bb.x0 + dx, bb.y1 + dy, text, fontweight="bold", fontsize=8.5, ha="right", va="bottom")


def save(fig, name: str) -> Path:
    """Write ``name``.pdf (vector, for the manuscript) to PAPER_FIGS; also a PNG preview if FIG_PNG=1."""
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER_FIGS / f"{name}.pdf")
    if os.environ.get("FIG_PNG") == "1":
        fig.savefig(PAPER_FIGS / f"{name}.png", dpi=600)
    plt.close(fig)
    print(f"wrote {PAPER_FIGS / (name + '.pdf')}")
    return PAPER_FIGS / f"{name}.pdf"
