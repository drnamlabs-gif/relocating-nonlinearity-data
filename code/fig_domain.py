"""The problem domain: what order of nonlinearity is, and why it is exact here.

(a) Fourier spectrum of each Boolean target. Weight sits at a single level for
    parity, which is what makes k a dial, and is spread for the multiplexer.
(b) The same quantity on measured data (SRBench), read off the held out error
    curve of polynomial fits; the circled degree is the estimate.
"""
import itertools, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmarks import parity_k, multiplexer6, fourier_spectrum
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

# ---------------- (b) measured data (SRBench): the order is an estimate
import glob, json
from paths import RESULTS
SETS = [("557_analcatdata_apnea1", "apnea1", "#1f77b4"), ("banana", "banana", "#d62728"),
        ("225_puma8NH", "puma8NH", "#2ca02c"), ("690_visualizing_galaxy", "galaxy", "#9467bd"),
        ("695_chatfield_4", "chatfield_4", "#8c564b"), ("560_bodyfat", "bodyfat", "#e377c2")]
for ds, lab, col in SETS:
    C = [json.load(open(f))["poly_cv_curve"] for f in
         glob.glob(os.path.join(RESULTS, "srbench_direct", f"{ds}_seed*.json"))]
    L = min(len(c) for c in C)
    err = 1 - np.median(np.array([c[:L] for c in C]), axis=0)
    k = int(np.argmin(err))
    bx.semilogy(range(1, L + 1), err, marker="o", ms=4, color=col, lw=1.6, label=lab)
    bx.plot(k + 1, err[k], marker="o", ms=10, mfc="none", mec=col, mew=1.6)
bx.set_xlabel("polynomial degree", fontsize=9)
bx.set_ylabel("held out relative error ($1-R^2$, 5-fold CV)", fontsize=9)
bx.set_title("(b) measured data: the order is an estimate (circled)", fontsize=9.8)
bx.set_xticks(range(1, 7)); bx.set_xlim(0.7, 6.3)
bx.grid(alpha=.25, which="both"); bx.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)

fig.tight_layout()
fig.savefig(OUT, dpi=175, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
