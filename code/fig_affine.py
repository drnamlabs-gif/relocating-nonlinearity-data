"""Illustration of Proposition 2: what an affine learner can and cannot do.

The same target, PAR_4, viewed through two evolved programs of different order.
The horizontal axis is the value of the program, the vertical axis the target.
An affine learner can only draw a straight line in this plane; a piecewise
monotone learner can draw any function of the program.
"""
import itertools, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FIGURES
os.makedirs(FIGURES, exist_ok=True)
OUT = os.path.join(FIGURES, "fig_affine_limit.png")
N, K = 8, 4
X = np.array(list(itertools.product([-1.0, 1.0], repeat=N)))
y = np.prod(X[:, :K], axis=1)

progs = [
    (X[:, :K].sum(axis=1), 1, r"$g=x_1+x_2+x_3+x_4$", "order 1"),
    (np.prod(X[:, :K], axis=1), K, r"$g=x_1x_2x_3x_4$", f"order {K}"),
]


def r2(pred, t):
    return 1 - np.sum((pred - t) ** 2) / np.sum((t - t.mean()) ** 2)


fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
rng = np.random.default_rng(0)

for ax, (g, order, expr, tag) in zip(axes, progs):
    ax.scatter(g + rng.normal(0, 0.055, len(g)), y + rng.normal(0, 0.045, len(y)),
               s=7, alpha=.30, color="#4a4a4a", edgecolors="none", zorder=2)

    # best affine learner
    a, b = np.polyfit(g, y, 1)
    xs = np.linspace(g.min() - .45, g.max() + .45, 200)
    ax.plot(xs, a * xs + b, color="#d62728", lw=2.1, ls="--", zorder=4,
            label=f"affine learner:  $R^2={r2(a*g+b, y):.2f}$")

    # best piecewise monotone learner: the mean of y within each attainable value
    lv = np.unique(g)
    means = np.array([y[g == v].mean() for v in lv])
    ax.step(lv, means, where="mid", color="#2ca02c", lw=2.1, zorder=3,
            label=f"piecewise learner:  $R^2={r2(means[np.searchsorted(lv,g)], y):.2f}$")
    ax.scatter(lv, means, s=34, color="#2ca02c", zorder=5)

    ax.set_xlabel(f"value of the evolved program,  {expr}", fontsize=9)
    ax.set_title(f"program of {tag}", fontsize=10)
    ax.set_ylim(-1.75, 1.75); ax.set_yticks([-1, 1])
    ax.set_xticks(lv)
    ax.grid(alpha=.25); ax.legend(fontsize=8, loc="upper center", framealpha=.95)

axes[0].set_ylabel("target  $\\mathrm{PAR}_4(\\mathbf{x})$", fontsize=9)
fig.suptitle("Target $\\mathrm{PAR}_4$ against the value of two evolved programs", fontsize=10.5)
fig.tight_layout()
fig.savefig(OUT, dpi=175, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
