# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Analysis of E4/E5 (SRBench). Reads results/srbench (pipelines, from VACC)
and results/srbench_direct (direct fits, same seeds and splits).

Prints:
  T1  per dataset x learner: median test R2 of f(x) direct vs f(g(x)) at d=1
      and d=4, Wilcoxon signed-rank paired by seed (same split).
  T2  best vs best per dataset: best pipeline config vs best direct model
      (incl. polynomial at the CV-estimated order), paired Wilcoxon.
  T3  order of the evolved features per learner (the claim: an affine
      learner forces the program to carry the order, expressive ones do not).
  T4  probe prediction vs outcome, and the probe's cost vs one GP run.
"""
import glob, json, os, sys
import numpy as np
from collections import defaultdict
from scipy.stats import wilcoxon, mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import RESULTS
from srbench_run import DATASETS_A, DATASETS_B

LEARN = ["lr", "tree", "rf", "gb", "mlp"]
SEEDS = range(30)
GAIN = 0.05        # probe rule: expressive if best ladder R2 - LR R2 > GAIN


SET = os.environ.get("SRB_SET", "srbench_aq")


def load():
    pipe = defaultdict(dict)        # (ds, method, d) -> seed -> rec
    for f in glob.glob(os.path.join(RESULTS, SET, "*", "*", "seed*.json")):
        r = json.load(open(f))
        pipe[(r["dataset"], r["method"], r["d"])][r["seed"]] = r
    direct = defaultdict(dict)      # ds -> seed -> rec
    for f in glob.glob(os.path.join(RESULTS, "srbench_direct", "*.json")):
        r = json.load(open(f))
        direct[r["dataset"]][r["seed"]] = r
    return pipe, direct


def paired(a, b):
    """a, b: dict seed -> value. Wilcoxon on common seeds; returns
    (median a, median b, p, n)."""
    k = sorted(set(a) & set(b))
    if len(k) < 5:
        return np.nan, np.nan, np.nan, len(k)
    x, y = np.array([a[i] for i in k]), np.array([b[i] for i in k])
    p = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
    return float(np.median(x)), float(np.median(y)), float(p), len(k)


def mark(ma, mb, p):
    if not np.isfinite(p) or p >= 0.05:
        return " "
    return "+" if ma > mb else "-"


def main():
    pipe, direct = load()
    print(f"pipeline cells: {len(pipe)}, runs: {sum(len(v) for v in pipe.values())}")

    print("\nT1  median test R2: direct f(x) | f(g) d=1 | f(g) d=4   (+/- = pipeline "
          "significantly better/worse than direct, Wilcoxon p<.05)")
    for grp, names in (("A", DATASETS_A), ("B", DATASETS_B)):
        print(f"--- group {grp}")
        for ds in names:
            if ds not in direct:
                continue
            row = [f"{ds[:22]:22s}"]
            for ln in LEARN:
                dx = {s: r[f"r2_{ln}"] for s, r in direct[ds].items()}
                cells = [f"{np.median(list(dx.values())):6.3f}"]
                for d in (1, 4):
                    g = {s: r["test_r2"] for s, r in pipe.get((ds, ln, d), {}).items()}
                    ma, mb, p, n = paired(g, dx)
                    cells.append(f"{ma:6.3f}{mark(ma, mb, p)}" if n >= 5 else "   -   ")
                row.append(f"{ln}:" + "|".join(cells))
            print("  ".join(row))
        print()

    print("T2  best vs best (median R2; best pipeline config vs best direct model "
          "incl. poly@CV order)")
    for ds in DATASETS_A + DATASETS_B:
        if ds not in direct:
            continue
        dcols = [f"r2_{l}" for l in LEARN] + ["r2_poly"]
        dmed = {c: np.median([r[c] for r in direct[ds].values()]) for c in dcols}
        bd = max(dmed, key=dmed.get)
        pcfg = {k: v for k, v in pipe.items() if k[0] == ds and len(v) >= 5}
        if not pcfg:
            continue
        pmed = {k: np.median([r["test_r2"] for r in v.values()]) for k, v in pcfg.items()}
        bp = max(pmed, key=pmed.get)
        ma, mb, p, n = paired({s: r["test_r2"] for s, r in pcfg[bp].items()},
                              {s: r[bd] for s, r in direct[ds].items()})
        print(f"  {ds[:24]:24s} pipe {bp[1]}_d{bp[2]} {ma:6.3f}  vs direct "
              f"{bd[3:]} {mb:6.3f}  p={p:.2g} n={n}  {mark(ma, mb, p)}"
              f"   poly deg {int(np.median([r['poly_degree'] for r in direct[ds].values()]))}"
              f" R2 {dmed['r2_poly']:.3f}")

    onl = defaultdict(dict)         # (ds, method, d) -> seed -> recomputed ONL record
    for f in glob.glob(os.path.join(RESULTS, SET + "_onl", "*", "*", "seed*.json")):
        r = json.load(open(f))
        onl[(r["dataset"], r["method"], r["d"])][r["seed"]] = r
    for eps in ("1e-4", "1e-2"):
        key = f"onl_max_{eps}"
        print(f"\nT3  ONL(g) by Definition 1 on the probe, eps={eps} (median of per-run "
              f"max over features; 11 = beyond degree 10)")
        for d in (1, 4):
            print(f"  d={d}: " + "  ".join(
                f"{ln}:{np.median([r[key] for (ds, m, dd), v in onl.items() if m == ln and dd == d for r in v.values()] or [np.nan]):.1f}"
                for ln in ["gp"] + LEARN))
        for d in (1, 4):
            nsig = 0
            for ds in DATASETS_A + DATASETS_B:
                lr = [r[key] for r in onl.get((ds, "lr", d), {}).values()]
                rf = [r[key] for r in onl.get((ds, "rf", d), {}).values()]
                if len(lr) >= 5 and len(rf) >= 5:
                    p = mannwhitneyu(lr, rf, alternative="greater").pvalue if sorted(lr) != sorted(rf) else 1.0
                    nsig += p < 0.05
                    print(f"  d={d} {ds[:24]:24s} ONL lr {np.median(lr):4.1f} vs rf "
                          f"{np.median(rf):4.1f}  p(lr>rf)={p:.2g}")
            print(f"  d={d}: lr > rf significant on {nsig} sets")

    print(f"\nT4  probe rule: expressive if max(direct tree/rf/gb/mlp) - direct lr > {GAIN}")
    hit = tot = 0
    for ds in DATASETS_A + DATASETS_B:
        if ds not in direct:
            continue
        dm = {l: np.median([r[f"r2_{l}"] for r in direct[ds].values()]) for l in LEARN}
        pred = "expr" if max(dm[l] for l in LEARN[1:]) - dm["lr"] > GAIN else "lin"
        lr_runs = {s: r["test_r2"] for s, r in pipe.get((ds, "lr", 4), {}).items()}
        best_nl, best_p = None, 1.0
        for ln in LEARN[1:]:
            g = {s: r["test_r2"] for s, r in pipe.get((ds, ln, 4), {}).items()}
            ma, mb, p, n = paired(g, lr_runs)
            if n >= 5 and ma > mb and p < best_p:
                best_nl, best_p = ln, p
        out = "expr" if best_p < 0.05 else "lin"
        tot += 1; hit += pred == out
        print(f"  {ds[:24]:24s} predict {pred:4s} outcome {out:4s} "
              f"({best_nl} p={best_p:.2g})")
    print(f"  correct {hit}/{tot}")
    ps = [r["poly_probe_seconds"] + r["ladder_seconds"]
          for v in direct.values() for r in v.values()]
    gs = [r["seconds"] for v in pipe.values() for r in v.values()]
    if ps and gs:
        print(f"  probe seconds median {np.median(ps):.2f} (max {max(ps):.1f}); "
              f"one GP run median {np.median(gs):.0f}s")


if __name__ == "__main__":
    main()
