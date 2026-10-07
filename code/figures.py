"""All figures for the LaSER Boolean and journal drafts."""
import glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import RESULTS as RES, FIGURES
OUTS = [FIGURES]

PAR = [f"parity{k}" for k in range(1, 7)]
KS = list(range(1, 7))
NAMES = {"gp": "GP", "lr": "LaSER-LR", "ridge": "LaSER-Ridge", "tree": "LaSER-Tree",
         "rf": "LaSER-RF", "gb": "LaSER-GB", "mlp": "LaSER-MLP"}
COL = {"gp": "#777777", "lr": "#d62728", "ridge": "#e377c2", "tree": "#2ca02c",
       "rf": "#1f77b4", "gb": "#9467bd", "mlp": "#ff7f0e"}
MK = {"gp": "x", "lr": "o", "ridge": "s", "tree": "^", "rf": "D", "gb": "v", "mlp": "P"}
ORDER = ["gp", "lr", "ridge", "tree", "rf", "gb", "mlp"]

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def finals(problem, method):
    out = []
    for f in sorted(glob.glob(f"{RES}/{problem}/{method}/seed*.json")):
        out.append(json.load(open(f))["final"])
    return out


def curve(problem, method, key):
    runs = []
    for f in sorted(glob.glob(f"{RES}/{problem}/{method}/seed*.json")):
        runs.append([g[key] for g in json.load(open(f))["log"]])
    return np.array(runs, dtype=float) if runs else None


def save(fig, name):
    for d in OUTS:
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, name), dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- figure 1
def fig_performance():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for m in ORDER:
        sr, r2 = [], []
        for p in PAR:
            F = finals(p, m)
            sr.append(100 * np.mean([f["test_acc"] >= 1.0 for f in F]) if F else np.nan)
            r2.append(np.median([f["test_r2"] for f in F]) if F else np.nan)
        ax[0].plot(KS, sr, marker=MK[m], color=COL[m], label=NAMES[m], lw=1.7, ms=5.5)
        ax[1].plot(KS, r2, marker=MK[m], color=COL[m], label=NAMES[m], lw=1.7, ms=5.5)
    ax[0].set_ylabel("success rate over 30 runs (%)")
    ax[0].set_title("(a) reliability")
    ax[1].set_ylabel("median held-out $R^2$")
    ax[1].set_title("(b) generalisation")
    ax[1].set_ylim(-0.15, 1.06)
    for a in ax:
        a.set_xlabel("order of nonlinearity of the target, parity-$k$")
        a.set_xticks(KS)
    ax[1].legend(fontsize=7.5, ncol=2, loc="lower left")
    save(fig, "fig1_performance_vs_order.png")


# ---------------------------------------------------------------- figure 2
def fig_relocation():
    """Order of the evolved representation, conditioned on the run succeeding.
    Conditioning matters: an unsuccessful run says nothing about what order the
    representation would have needed, so unconditional medians understate the
    constraint on the linear learners at high k."""
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ax[0].plot(KS, KS, color="#b0b0b0", lw=7, solid_capstyle="round", zorder=0,
               label="diagonal: representation carries all of it")
    ax[0].axhline(1, color="k", ls=":", lw=1.3, zorder=1,
                  label="order-1 sufficient representation")
    for m in ORDER:
        if m == "gp":
            continue
        v, n = [], []
        for p in PAR:
            S = [f for f in finals(p, m) if f["test_acc"] >= 1.0]
            v.append(np.median([f["onl_semantic"] for f in S]) if S else np.nan)
            n.append(100 * len(S) / 30)
        ax[0].plot(KS, v, marker=MK[m], color=COL[m], label=NAMES[m], lw=1.8, ms=6, zorder=2)
        ax[1].plot(KS, n, marker=MK[m], color=COL[m], label=NAMES[m], lw=1.8, ms=6)
    ax[0].set_ylabel("order of nonlinearity of the evolved representation $g$")
    ax[0].set_title("(a) among successful runs only")
    ax[0].set_yticks(range(0, 7))
    ax[0].legend(fontsize=7.2, loc="upper left")
    ax[1].set_ylabel("success rate over 30 runs (%)")
    ax[1].set_title("(b) how often that representation is found")
    for a in ax:
        a.set_xlabel("order of nonlinearity of the target, parity-$k$")
        a.set_xticks(KS)
    fig.suptitle("A linear learner pins the representation to the diagonal; "
                 "a nonlinear one does not", fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig2_order_relocation.png")


# ---------------------------------------------------------------- figure 3
def fig_baldwin(methods=("lr", "rf")):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True, sharey=True)
    for i, p in enumerate(PAR):
        a = axes[i // 3][i % 3]
        for m in methods:
            raw, lrn = curve(p, m, "raw_test_acc"), curve(p, m, "test_acc")
            if raw is None:
                continue
            g = np.arange(raw.shape[1])
            a.plot(g, lrn.mean(0), color=COL[m], lw=1.8,
                   label=f"{NAMES[m]}, after learning")
            a.plot(g, raw.mean(0), color=COL[m], lw=1.4, ls="--",
                   label=f"{NAMES[m]}, innate")
            a.fill_between(g, raw.mean(0), lrn.mean(0), color=COL[m], alpha=.10)
        a.axhline(0.5, color="k", lw=.8, ls=":")
        a.set_title(f"parity-{i+1}   (order {i+1})", fontsize=9)
        a.set_ylim(0.25, 1.03)
        if i // 3 == 1:
            a.set_xlabel("generation")
        if i % 3 == 0:
            a.set_ylabel("held-out accuracy")
    axes[0][0].legend(fontsize=6.8, loc="lower right")
    fig.suptitle("Innate behaviour does not catch up with learned behaviour: "
                 "the shaded gap is what lifetime learning contributes", fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig3_baldwin_dynamics.png")


# ---------------------------------------------------------------- figure 4
def fig_gap():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for m in ORDER:
        if m == "gp":
            continue
        for j, p in enumerate(["parity3", "parity6"]):
            raw, lrn = curve(p, m, "raw_test_acc"), curve(p, m, "test_acc")
            if raw is None:
                continue
            gap = (lrn - raw).mean(0)
            ax[j].plot(np.arange(len(gap)), gap, color=COL[m], lw=1.7, label=NAMES[m])
    for j, p in enumerate(["parity-3  (order 3)", "parity-6  (order 6)"]):
        ax[j].set_title(p); ax[j].set_xlabel("generation")
        ax[j].set_ylabel("accuracy gained by lifetime learning")
    ax[0].legend(fontsize=7.5, ncol=2)
    fig.suptitle("The contribution of learning widens over evolutionary time "
                 "rather than closing", fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig4_learning_gap.png")


# ---------------------------------------------------------------- figure 5
def fig_assimilation():
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ms = [m for m in ORDER]
    w = 0.8 / len(PAR)
    for i, p in enumerate(PAR):
        v = [100 * np.mean([f["perfect_innate"] for f in finals(p, m)]) for m in ms]
        ax.bar(np.arange(len(ms)) + i * w - 0.4, v, w, label=f"parity-{i+1}")
    ax.set_xticks(np.arange(len(ms)))
    ax.set_xticklabels([NAMES[m] for m in ms], rotation=18, fontsize=8)
    ax.set_ylabel("% of runs reaching perfect innateness")
    ax.set_title("Genetic assimilation occurs only where the target's order of "
                 "nonlinearity is lowest", fontsize=10)
    ax.legend(fontsize=7, ncol=6)
    fig.tight_layout()
    save(fig, "fig5_assimilation.png")


if __name__ == "__main__":
    fig_performance(); fig_relocation(); fig_baldwin(); fig_gap(); fig_assimilation()


# ---------------------------------------------------------------- figure 6
def fig_baldwin_regression():
    """Innate vs learned R^2 on the two continuous targets."""
    import baldwin_all as BA
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), sharey=True)
    for j, (p, ttl) in enumerate([("nguyen11", "Nguyen-11,  $xy$   (order 2)"),
                                  ("nguyen8", r"Nguyen-8,  $\sqrt{x}$   (order 8)")]):
        a = axes[j]
        for m in ["gp", "lr", "rf"]:
            I, L = BA.trajectories(p, m)
            if I is None:
                continue
            i, l = np.clip(I, -2, 1).mean(0), np.clip(L, -2, 1).mean(0)
            g = np.arange(len(i))
            a.plot(g, l, color=COL[m], lw=1.9, label=f"{NAMES[m]}, after learning")
            a.plot(g, i, color=COL[m], lw=1.4, ls="--", label=f"{NAMES[m]}, innate")
            a.fill_between(g, i, l, color=COL[m], alpha=.10)
        a.axhline(0, color="k", lw=.8, ls=":")
        a.set_title(ttl, fontsize=9.5); a.set_xlabel("generation")
        a.set_ylim(-2.1, 1.1)
    axes[0].set_ylabel("$R^2$ on the training set")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Canonical GP assimilates innate behaviour; "
                 "every LaSER variant does not", fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig6_baldwin_regression.png")


if __name__ == "__main__":
    fig_baldwin_regression()
