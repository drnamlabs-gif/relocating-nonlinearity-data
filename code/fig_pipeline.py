"""Schematic contrasting canonical GP with the arrangement studied here."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FIGURES
os.makedirs(FIGURES, exist_ok=True)
OUT = os.path.join(FIGURES, "fig0_pipeline.png")
EVO, LRN, PLN = "#cfe3f5", "#f7d9c4", "#ececec"
H = 0.15


def box(ax, x, y, w, text, fc, fs=8.8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, H, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc, ec="#4a4a4a", lw=1.0))
    ax.text(x + w / 2, y + H / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal")


def arrow(ax, x0, x1, y, label=None):
    """Arrow between boxes; any label is placed clear of the boxes, above them."""
    ax.add_patch(FancyArrowPatch((x0, y + H / 2), (x1, y + H / 2), arrowstyle="-|>",
                                 mutation_scale=11, lw=1.1, color="#4a4a4a"))
    if label:
        ax.text((x0 + x1) / 2, y + H + 0.022, label, ha="center", va="bottom",
                fontsize=7.6, style="italic", color="#333")


fig, ax = plt.subplots(figsize=(10.4, 5.0))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

# ------------------------------------------------ row 1: canonical GP
y = 0.70
ax.text(0.012, 0.965, "Canonical genetic programming: the program is the answer",
        fontsize=9.8, fontweight="bold")
ax.text(0.012, 0.918, "the program must build all of the target's nonlinearity itself",
        fontsize=8.2, style="italic", color="#b03030")
box(ax, 0.02, y, 0.10, "inputs\n$\\mathbf{x}$", PLN)
box(ax, 0.19, y, 0.18, "evolved program\n$g$", EVO, bold=True)
box(ax, 0.44, y, 0.16, "output\n$g(\\mathbf{x})$", PLN)
box(ax, 0.67, y, 0.14, "loss against\n$y$", PLN)
for a, b in [(0.125, 0.185), (0.375, 0.435), (0.605, 0.665)]:
    arrow(ax, a, b, y)
arrow(ax, 0.815, 0.875, y)
ax.text(0.885, y + H / 2, "fitness", fontsize=8.8, va="center", ha="left")

# ------------------------------ row 2: the arrangement studied here
y = 0.22
ax.text(0.012, 0.505,
        "Program as representation: a downstream learner completes the answer",
        fontsize=9.8, fontweight="bold")
ax.text(0.012, 0.458, "the program builds only what the learner cannot supply",
        fontsize=8.2, style="italic", color="#1f6f3f")
box(ax, 0.02, y, 0.10, "inputs\n$\\mathbf{x}$", PLN)
box(ax, 0.19, y, 0.18, "evolved program\n$g$", EVO, bold=True)
box(ax, 0.44, y, 0.16, "learner $f$\nrefitted every\ngeneration", LRN, bold=True)
box(ax, 0.67, y, 0.14, "loss against\n$y$", PLN)
arrow(ax, 0.125, 0.185, y)
arrow(ax, 0.375, 0.435, y, "semantic vector")
arrow(ax, 0.605, 0.665, y, "prediction")
arrow(ax, 0.815, 0.875, y)
ax.text(0.885, y + H / 2, "fitness", fontsize=8.8, va="center", ha="left")
ax.text(0.520, y - 0.048, "parameters discarded, never inherited",
        ha="center", fontsize=7.8, style="italic", color="#333")

# the new measurement
ax.annotate("", xy=(0.28, y - 0.006), xytext=(0.28, y - 0.072),
            arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#b03030"))
ax.text(0.28, y - 0.112, "we measure the order of nonlinearity of $g$ here",
        ha="center", fontsize=8.4, color="#b03030")

fig.savefig(OUT, dpi=175, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
