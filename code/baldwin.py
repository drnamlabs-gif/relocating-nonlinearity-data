"""Baldwin dynamics: does the innate (pre-learning) behaviour improve over
generations, or does evolution instead make the representation more learnable?

Two hypotheses are separable from the per-generation logs:

  A  genetic assimilation: raw accuracy rises over generations and the gap
     between learned and raw accuracy closes, so learning becomes redundant.
  B  evolution of learnability: learned accuracy rises while raw accuracy stays
     flat or falls, so the gap widens and evolution is shaping the
     representation for the learner rather than replacing it.
"""
import glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS as RES
PROBS = [f"parity{k}" for k in range(1, 7)] + ["mux6"]
METHODS = ["gp", "lr", "ridge", "tree", "rf", "gb", "mlp"]


def curves(problem, method, key):
    """Mean and sd over seeds of one logged quantity, per generation."""
    runs = []
    for f in sorted(glob.glob(f"{RES}/{problem}/{method}/seed*.json")):
        log = json.load(open(f))["log"]
        runs.append([g[key] for g in log])
    if not runs:
        return None, None
    a = np.array(runs, dtype=float)
    return a.mean(axis=0), a.std(axis=0)


def classify(problem, method, tol=0.05):
    raw, _ = curves(problem, method, "raw_test_acc")
    lrn, _ = curves(problem, method, "test_acc")
    if raw is None:
        return None
    d_raw = raw[-1] - raw[0]
    d_lrn = lrn[-1] - lrn[0]
    gap0, gap1 = lrn[0] - raw[0], lrn[-1] - raw[-1]
    if lrn[-1] < 0.6:
        label = "no solution"
    elif gap1 < tol:
        label = "assimilated"
    elif gap1 > gap0 + tol:
        label = "learnability evolves"
    elif d_raw < -tol:
        label = "innate abandoned"
    else:
        label = "learning retained"
    return dict(raw0=raw[0], raw1=raw[-1], lrn0=lrn[0], lrn1=lrn[-1],
                d_raw=d_raw, d_lrn=d_lrn, gap0=gap0, gap1=gap1, label=label)


def main():
    print("Baldwin dynamics, mean over 30 runs, generation 0 vs generation 99")
    print("raw = innate behaviour of the evolved representation before learning")
    print("lrn = behaviour after the lifetime learner is fitted\n")
    hdr = (f"{'problem':9s}{'method':7s}{'raw0':>7s}{'raw1':>7s}{'d_raw':>8s}"
           f"{'lrn0':>7s}{'lrn1':>7s}{'gap0':>7s}{'gap1':>7s}  verdict")
    print(hdr); print("-" * len(hdr))
    for p in PROBS:
        for m in METHODS:
            c = classify(p, m)
            if c is None:
                continue
            print(f"{p:9s}{m:7s}{c['raw0']:7.3f}{c['raw1']:7.3f}{c['d_raw']:+8.3f}"
                  f"{c['lrn0']:7.3f}{c['lrn1']:7.3f}{c['gap0']:7.3f}{c['gap1']:7.3f}"
                  f"  {c['label']}")
        print()


if __name__ == "__main__":
    main()
