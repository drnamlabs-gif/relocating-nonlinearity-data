# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Paper numbers for Section 4.6 (SRBench): writes paper/tab_srbench.tex and
prints every count quoted in the text. Reads results/srbench_aq,
results/srbench_aq_onl and results/srbench_direct (all 30 seeds)."""
import glob, json, os, sys
import numpy as np
from collections import defaultdict
from scipy.stats import wilcoxon, mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import ROOT, RESULTS
from srbench_run import DATASETS_A, DATASETS_B, load_srbench

SET = "srbench_aq"
LEARN = ["lr", "tree", "rf", "gb", "mlp"]
NAME = {"lr": "LR", "tree": "Tree", "rf": "Forest", "gb": "Boost", "mlp": "MLP",
        "gp": "GP", "poly": "Poly"}
SHORT = {"556_analcatdata_apnea2": "apnea2", "557_analcatdata_apnea1": "apnea1",
         "banana": "banana", "225_puma8NH": "puma8NH", "522_pm10": "pm10",
         "547_no2": "no2", "titanic": "titanic", "229_pwLinear": "pwLinear",
         "230_machine_cpu": "machine\\_cpu", "690_visualizing_galaxy": "galaxy",
         "695_chatfield_4": "chatfield\\_4", "560_bodyfat": "bodyfat",
         "1027_ESL": "ESL", "529_pollen": "pollen"}


def load():
    pipe, onl, direct = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for f in glob.glob(os.path.join(RESULTS, SET, "*", "*", "seed*.json")):
        r = json.load(open(f)); pipe[(r["dataset"], r["method"], r["d"])][r["seed"]] = r
    for f in glob.glob(os.path.join(RESULTS, SET + "_onl", "*", "*", "seed*.json")):
        r = json.load(open(f)); onl[(r["dataset"], r["method"], r["d"])][r["seed"]] = r
    for f in glob.glob(os.path.join(RESULTS, "srbench_direct", "*.json")):
        r = json.load(open(f)); direct[r["dataset"]][r["seed"]] = r
    return pipe, onl, direct


def paired(a, b):
    k = sorted(set(a) & set(b))
    x, y = np.array([a[i] for i in k]), np.array([b[i] for i in k])
    p = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
    return float(np.median(x)), float(np.median(y)), float(p)


def verdict(ma, mb, p):
    return 0 if p >= 0.05 else (1 if ma > mb else -1)


def fmt(v, bold=False, ital=False):
    s = f"{v:.3f}".replace("-", "$-$") if v < 0 else f"{v:.3f}"
    if bold:
        s = f"\\textbf{{{s}}}"
    if ital:
        s = f"\\emph{{{s}}}"
    return s


def main():
    pipe, onl, direct = load()
    print("runs", sum(len(v) for v in pipe.values()),
          "onl", sum(len(v) for v in onl.values()))
    allds = DATASETS_A + DATASETS_B

    # ---- same learner on g versus on x, per d -----------------------------
    print("\nf(g) vs f(x), same learner: wins/ties/losses over 14 sets "
          "(group A wins / 10)")
    for d in (1, 4):
        for ln in LEARN:
            c = {1: 0, 0: 0, -1: 0}; ca = 0
            for ds in allds:
                dx = {s: r[f"r2_{ln}"] for s, r in direct[ds].items()}
                g = {s: r["test_r2"] for s, r in pipe[(ds, ln, d)].items()}
                v = verdict(*paired(g, dx)); c[v] += 1
                ca += v == 1 and ds in DATASETS_A
            print(f"  d={d} {ln:5s} win {c[1]:2d} tie {c[0]:2d} loss {c[-1]:2d}"
                  f"   group A wins {ca}")

    # ---- table rows ------------------------------------------------------
    rows, poly_vs, bvb = [], {1: 0, 0: 0, -1: 0}, {1: 0, 0: 0, -1: 0}
    lr_gap = []
    for ds in allds:
        D = direct[ds]
        X, _ = load_srbench(ds)
        deg = int(np.median([r["poly_degree"] for r in D.values()]))
        dmed = {c: np.median([r[f"r2_{c}"] for r in D.values()]) for c in LEARN + ["poly"]}
        bd = max(LEARN, key=dmed.get)                       # best direct learner
        pmed = {(m, d): np.median([r["test_r2"] for r in pipe[(ds, m, d)].values()])
                for m in ["gp"] + LEARN for d in (1, 4) if (ds, m, d) in pipe}
        bp = max(pmed, key=pmed.get)
        P = {s: r["test_r2"] for s, r in pipe[(ds,) + bp].items()}
        ma, mb, p = paired(P, {s: r[f"r2_{bd}"] for s, r in D.items()})
        v_bd = verdict(ma, mb, p); bvb[v_bd] += 1
        ma2, mpoly, p2 = paired(P, {s: r["r2_poly"] for s, r in D.items()})
        v_poly = verdict(ma2, mpoly, p2); poly_vs[v_poly] += 1
        lrx = dmed["lr"]
        lrg_d = {s: r["test_r2"] for s, r in pipe[(ds, "lr", 1)].items()}
        mlg, _, plg = paired(lrg_d, {s: r["r2_lr"] for s, r in D.items()})
        lr_gap.append((ds, lrx, mlg, plg))
        key = "onl_max_1e-2"
        olr = [r[key] for r in onl[(ds, "lr", 1)].values()]
        orf = [r[key] for r in onl[(ds, "rf", 1)].values()]
        po = mannwhitneyu(olr, orf, alternative="greater").pvalue
        rows.append(dict(ds=ds, n=len(X), p=X.shape[1], deg=deg, poly=dmed["poly"],
                         lrx=lrx, lrg=mlg, plg=plg, bd=bd, bdv=dmed[bd],
                         bp=bp, bpv=pmed[bp], pbd=p, vbd=v_bd, vpoly=v_poly,
                         olr=np.median(olr), orf=np.median(orf), po=po))
        print(f"  {ds[:22]:22s} deg {deg} poly {dmed['poly']:.3f} | bestdir {bd} "
              f"{dmed[bd]:.3f} | bestpipe {bp} {pmed[bp]:.3f} p={p:.2g} v={v_bd} "
              f"| vs poly v={v_poly} | ONL lr {np.median(olr)} rf {np.median(orf)} p={po:.2g}")
    print("best pipeline vs best direct", bvb, " vs poly@order", poly_vs)

    # ---- ONL summary -----------------------------------------------------
    for key in ("onl_max_1e-2", "onl_max_1e-4"):
        for d in (1, 4):
            sig = [ds for ds in allds if mannwhitneyu(
                [r[key] for r in onl[(ds, "lr", d)].values()],
                [r[key] for r in onl[(ds, "rf", d)].values()],
                alternative="greater").pvalue < 0.05]
            rev = [ds for ds in allds if mannwhitneyu(
                [r[key] for r in onl[(ds, "lr", d)].values()],
                [r[key] for r in onl[(ds, "rf", d)].values()],
                alternative="less").pvalue < 0.05]
            print(f"{key} d={d}: lr>rf on {len(sig)} {[SHORT[s] for s in sig]}; "
                  f"rf>lr on {len(rev)} {[SHORT[s] for s in rev]}")
        allv = {ln: np.median([r[key] for ds in allds for r in onl[(ds, ln, 1)].values()])
                for ln in ["gp"] + LEARN}
        print("  pooled d=1 medians", allv)
    # group medians of LR ONL
    for grp, names in (("A", DATASETS_A), ("B", DATASETS_B)):
        v = [r["onl_max_1e-2"] for ds in names for r in onl[(ds, "lr", 1)].values()]
        print(f"group {grp} lr d=1 ONL(1e-2) median {np.median(v)}")

    # ---- probe rule ------------------------------------------------------
    hit = 0
    for ds in allds:
        dm = {l: np.median([r[f"r2_{l}"] for r in direct[ds].values()]) for l in LEARN}
        pred = max(dm[l] for l in LEARN[1:]) - dm["lr"] > 0.05
        lrr = {s: r["test_r2"] for s, r in pipe[(ds, "lr", 4)].items()}
        out = False
        for ln in LEARN[1:]:
            ma, mb, p = paired({s: r["test_r2"] for s, r in pipe[(ds, ln, 4)].items()}, lrr)
            out |= (ma > mb and p < 0.05)
        hit += pred == out
        print(f"  probe {SHORT[ds]:14s} predict {'expr' if pred else 'lin '} outcome "
              f"{'expr' if out else 'lin'}")
    print("probe correct", hit, "/ 14")
    ps = [r["poly_probe_seconds"] + r["ladder_seconds"] for v in direct.values() for r in v.values()]
    gs = [r["seconds"] for v in pipe.values() for r in v.values()]
    print(f"probe s median {np.median(ps):.2f} max {max(ps):.1f}; GP run s median "
          f"{np.median(gs):.0f} IQR {np.percentile(gs,25):.0f}-{np.percentile(gs,75):.0f}")

    # ---- LaTeX table -----------------------------------------------------
    L = []
    for i, r in enumerate(rows):
        if i == len(DATASETS_A):
            L.append("\\midrule")
        R = lambda v: round(float(v), 3)
        best = max(R(r["poly"]), R(r["bdv"]), R(r["bpv"]))
        pipe_cell = fmt(r["bpv"], bold=R(r["bpv"]) == best, ital=r["vbd"] == 1)
        dir_cell = fmt(r["bdv"], bold=R(r["bdv"]) == best, ital=r["vbd"] == -1)
        poly_cell = fmt(r["poly"], bold=R(r["poly"]) == best)
        lrg = fmt(r["lrg"], ital=r["plg"] < 0.05 and r["lrg"] > r["lrx"])
        onl_cell = (f"\\emph{{{r['olr']:g}}} / {r['orf']:g}" if r["po"] < 0.05
                    else f"{r['olr']:g} / {r['orf']:g}")
        m, d = r["bp"]
        L.append(f"{SHORT[r['ds']]} & {r['n']} & {r['p']} & {r['deg']} & {poly_cell} & "
                 f"{fmt(r['lrx'])} & {lrg} & {NAME[r['bd']]} {dir_cell} & "
                 f"{NAME[m]}$_{d}$ {pipe_cell} & {onl_cell} \\\\")
    tex = ("\\begin{tabular}{lrrrrrrlll}\n\\toprule\n"
           "\\textbf{Dataset} & $n$ & $p$ & \\textbf{Ord.} & \\textbf{Poly} & "
           "\\textbf{LR}$(\\bx)$ & \\textbf{LR}$(g)$ & \\textbf{Best direct} & "
           "\\textbf{Best pipeline} & $\\ONL(g)$ \\textbf{LR/Forest} \\\\\n\\midrule\n"
           + "\n".join(L) + "\n\\bottomrule\n\\end{tabular}\n")
    os.makedirs(os.path.join(ROOT, "paper"), exist_ok=True)
    open(os.path.join(ROOT, "paper", "tab_srbench.tex"), "w", encoding="utf-8").write(tex)
    print("wrote paper/tab_srbench.tex")


if __name__ == "__main__":
    main()
