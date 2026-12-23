"""
Shared Publication Styling, Okabe-Ito Colorblind-Safe Palette, STIX Serif Typography,
and Dual Type-42 Vector PDF + 300-DPI PNG Export Helpers.
"""

from __future__ import annotations

import os
from typing import Dict
import matplotlib.pyplot as plt

COL_BLUE = "#0072B2"
COL_VERMILION = "#D55E00"
COL_GREEN = "#009E73"
COL_PURPLE = "#CC79A7"
COL_AMBER = "#E69F00"
COL_SKY = "#56B4E9"
COL_NAVY = "#0F172A"
COL_GRAY = "#64748B"


def configure_publication_style() -> None:
    """Apply classical serif + STIX math styling with Type-42 TrueType vector PDF embedding."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Georgia", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 10.2,
        "axes.titlesize": 11.2,
        "axes.labelsize": 10.4,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.8,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.85,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.75,
        "figure.dpi": 150,
    })


def style_axes(ax) -> None:
    """Despine top/right borders and apply subtle academic major gridlines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", linestyle="-", color="#E2E8F0", linewidth=0.75, zorder=0)
    ax.tick_params(direction="out", length=3.5, width=0.8, colors="#334155")


def save_publication_figure(fig, stem: str, output_dir: str) -> Dict[str, str]:
    """Save both 300-DPI raster PNG and Type-42 TrueType vector PDF."""
    os.makedirs(output_dir, exist_ok=True)
    png_path = os.path.join(output_dir, f"{stem}.png")
    pdf_path = os.path.join(output_dir, f"{stem}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    return {"png": png_path, "pdf": pdf_path}
