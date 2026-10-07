"""The problem domain: what order of nonlinearity is, and why it is exact here.

(a) Fourier spectrum of each Boolean target. Weight sits at a single level for
    parity, which is what makes k a dial, and is spread for the multiplexer.
(b) The same quantity on the two continuous targets, where it is read off a
    curve and therefore moves with the tolerance one chooses.
"""
import itertools, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmarks import parity_k, multiplexer6, fourier_spectrum, load_continuous
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

from paths import FIGURES
os.makedirs(FIGURES, exist_ok=True)
OUT = os.path.join(FIGURES, "fig_domain.png")
N = 8
Xc = np.array(list(itertools.product([-1.0, 1.0], repeat=N)))

names = [f"$\\mathrm{{PAR}}_{k}$" for k in range(1, 7)] + [r"$\mathrm{MUX}_6$"]
vals = [parity_k(Xc, k) for k in range(1, 7)] + [multiplexer6(Xc)]
S = np.array([fourier_spectrum(N, v) for v in vals])

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.6, 3.9),
                             gridspec_kw={"width_ratios": [1.15, 1]})

im = ax.imshow(S[:, :7], cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(7)); ax.set_xticklabels(range(7))
ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=9)
ax.set_xlabel("degree of the Fourier component", fontsize=9)
ax.set_title("(a) Boolean targets: the spectrum is exact", fontsize=9.8)
for i in range(len(names)):
    for j in range(7):
        if S[i, j] > 0.005:
            ax.text(j, i, f"{S[i,j]:.2f}", ha="center", va="center", fontsize=7.2,
                    color="white" if S[i, j] > .5 else "#1a1a1a")
    order = int(max(j for j in range(N + 1) if S[i, j] > 1e-9))
    ax.text(7.05, i, f"order {order}", va="center", fontsize=8.2)
ax.set_xlim(-0.5, 8.6)
fig.colorbar(im, ax=ax, fraction=.035, pad=.14, label="share of the spectrum")

# ---------------- (b) continuous targets: the same quantity is a judgement call
for name, lab, col in [("nguyen11", r"Nguyen-11, $xy$", "#1f77b4"),
                       ("nguyen8", r"Nguyen-8, $\sqrt{x}$", "#d62728")]:
    X, y = load_continuous(name, n_points=1000, seed=42)
    var, errs = np.var(y), []
    for d in range(1, 11):
        Z = PolynomialFeatures(degree=d).fit_transform(X)
        pred = LinearRegression().fit(Z, y).predict(Z)
        errs.append(np.mean((pred - y) ** 2) / var)
    bx.semilogy(range(1, 11), np.maximum(errs, 1e-17), marker="o", ms=4.5,
                color=col, lw=1.8, label=lab)
for eps, ls in [(1e-2, ":"), (1e-4, "--"), (1e-6, "-.")]:
    bx.axhline(eps, color="#666", lw=1.0, ls=ls)
    bx.text(10.25, eps, f"$\\varepsilon={eps:g}$", fontsize=7.6, va="center")
bx.set_xlabel("polynomial degree", fontsize=9)
bx.set_ylabel("relative squared error", fontsize=9)
bx.set_title("(b) continuous targets: the order depends on $\\varepsilon$", fontsize=9.8)
bx.set_xticks(range(1, 11)); bx.set_xlim(0.6, 10.2)
bx.grid(alpha=.25); bx.legend(fontsize=8, loc="lower left")

fig.tight_layout()
fig.savefig(OUT, dpi=175, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
