"""One look for every lesson chart.

The colors are a validated categorical palette: the first three stay distinct
for readers with color-vision deficiency, on a white surface. Charts never rely
on color alone: every chart in a lesson sits next to a table of the same numbers.
Swap the values here to restyle every lesson at once.
"""
from __future__ import annotations

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA = SERIES[:3]
INK = "#191919"            # titles, values
INK_SECONDARY = "#666666"  # axis labels, ticks, legends
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"


def use_lesson_style() -> None:
    """Apply the lesson look to matplotlib. Call once at the top of a notebook."""
    import matplotlib as mpl
    from cycler import cycler

    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.family": "sans-serif", "font.size": 10,
        "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 12,
        "axes.labelcolor": INK_SECONDARY, "axes.labelsize": 10,
        "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "lines.linewidth": 2, "lines.markersize": 8,
        "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": INK_SECONDARY,
        "axes.prop_cycle": cycler(color=SERIES),
    })
