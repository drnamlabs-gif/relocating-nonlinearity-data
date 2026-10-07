"""Aggregate the sweep into the tables that test the order-of-nonlinearity
prediction:

  H1  LaSER-LR needs the GP to supply the target's full order of
      nonlinearity, so its performance must decay with ONL(target).
  H2  A nonlinear lifetime learner only needs a sufficient statistic, so the
      ONL of the *evolved representation* stays low while performance holds.
  H3  Where no low-order sufficient statistic exists (mux6), no learner helps.
  H4  The stronger the learner, the less evolution has to internalise, so
      genetic assimilation ("perfect innateness") becomes rarer.
"""
import itertools, json, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmarks import (NGUYEN, load_continuous, load_boolean,
                        estimate_onl, fourier_degree)
from scipy.stats import wilcoxon

NAMES = {"gp": "GP", "lr": "LaSER-LR", "ridge": "LaSER-Ridge", "tree": "LaSER-Tree",
         "rf": "LaSER-RF", "gb": "LaSER-GB", "mlp": "LaSER-MLP"}
ORDER = ["gp", "lr", "ridge", "tree", "rf", "gb", "mlp"]


def load_results(root):
    rows = []
    for prob in sorted(os.listdir(root)):
        pd_ = os.path.join(root, prob)
        if not os.path.isdir(pd_):
            continue
        for meth in sorted(os.listdir(pd_)):
            md = os.path.join(pd_, meth)
            if not os.path.isdir(md):
                continue
            for fn in sorted(os.listdir(md)):
                if not fn.endswith(".json"):
                    continue
                with open(os.path.join(md, fn)) as f:
                    rows.append(json.load(f)["final"])
    return pd.DataFrame(rows)


def target_onl(problem, n_bits=8):
    if problem in NGUYEN:
        X, y = load_continuous(problem, n_points=1000, seed=42)
        return estimate_onl(X, y, max_deg=10)
    X, y = load_boolean(problem, n_bits=n_bits, seed=42)
    Xc = np.array(list(itertools.product([-1.0, 1.0], repeat=n_bits)))
    from benchmarks import parity_k, multiplexer6
    yc = parity_k(Xc, int(problem[6:])) if problem.startswith("parity") else multiplexer6(Xc)
    return fourier_degree(n_bits, yc)


import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS, TABLES

def main(root=RESULTS):
    df = load_results(root)
    if df.empty:
        print("no results yet"); return
    df["method"] = pd.Categorical(df["method"], ORDER, ordered=True)
    probs = sorted(df["problem"].unique(),
                   key=lambda p: (0 if p.startswith("parity") else 1 if p == "mux6" else 2, p))
    onl = {p: target_onl(p) for p in probs}

    print(f"runs collected: {len(df)}\n")

    print("=" * 78)
    print("TABLE 1  median held-out R^2   (rows: problem with its target ONL)")
    print("=" * 78)
    t = df.pivot_table(index="problem", columns="method", values="test_r2", aggfunc="median")
    t = t.reindex(probs)
    t.insert(0, "ONL", [onl[p] for p in probs])
    print(t.round(4).to_string())

    print("\n" + "=" * 78)
    print("TABLE 2  ONL of the EVOLVED representation g  (median over seeds)")
    print("         H2: nonlinear learners should keep this LOW while R^2 stays high")
    print("=" * 78)
    t2 = df.pivot_table(index="problem", columns="method", values="onl_semantic", aggfunc="median")
    t2 = t2.reindex(probs)
    t2.insert(0, "ONL_target", [onl[p] for p in probs])
    print(t2.round(2).to_string())

    print("\n" + "=" * 78)
    print("TABLE 3  success rate %  (boolean: held-out accuracy == 1.0;")
    print("                          continuous: held-out R^2 >= 0.99)")
    print("=" * 78)
    if "test_acc" in df.columns:
        df["success"] = np.where(df["test_acc"].notna(),
                                 df["test_acc"] >= 1.0, df["test_r2"] >= 0.99)
    else:
        df["success"] = df["test_r2"] >= 0.99
    t3 = df.pivot_table(index="problem", columns="method", values="success",
                        aggfunc=lambda s: 100 * np.mean(s)).reindex(probs)
    t3.insert(0, "ONL", [onl[p] for p in probs])
    print(t3.round(1).to_string())

    print("\n" + "=" * 78)
    print("TABLE 4  Wilcoxon: LaSER-LR vs each nonlinear learner (held-out R^2)")
    print("=" * 78)
    for p in probs:
        sub = df[df["problem"] == p]
        lr = sub[sub["method"] == "lr"].sort_values("seed")["test_r2"].values
        out = []
        for m in ["tree", "rf", "gb", "mlp"]:
            o = sub[sub["method"] == m].sort_values("seed")["test_r2"].values
            if len(o) != len(lr) or len(lr) == 0:
                out.append(f"{m}:n/a"); continue
            try:
                _, pv = wilcoxon(lr, o)
            except ValueError:
                out.append(f"{m}:tie"); continue
            tag = "LR" if np.median(lr) > np.median(o) else NAMES[m].replace("LaSER-", "")
            out.append(f"{m}:p={pv:.1g}{'*' if pv < 0.05 else ''}->{tag}")
        print(f"  {p:10s} ONL={onl[p]:<3}" + "  ".join(out))

    print("\n" + "=" * 78)
    print("TABLE 5  H4 -- genetic assimilation: % of runs reaching perfect")
    print("         innateness (raw pre-learning training error == 0)")
    print("=" * 78)
    t5 = df.pivot_table(index="problem", columns="method", values="perfect_innate",
                        aggfunc=lambda s: 100 * np.mean(s)).reindex(probs)
    print(t5.round(1).to_string())

    print("\n" + "=" * 78)
    print("TABLE 6  median tree size (nodes) of the evolved representation")
    print("=" * 78)
    print(df.pivot_table(index="problem", columns="method", values="nodes",
                         aggfunc="median").reindex(probs).round(1).to_string())

    os.makedirs(TABLES, exist_ok=True)
    df.to_csv(os.path.join(TABLES, "all_results.csv"), index=False)
    for nm, tab in [("r2", t), ("onl_g", t2), ("success", t3), ("innate", t5)]:
        tab.to_csv(os.path.join(TABLES, f"{nm}.csv"))
    print(f"\nwrote {TABLES}/*.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else RESULTS)
