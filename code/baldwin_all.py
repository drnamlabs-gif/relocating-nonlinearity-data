"""Quantify the Baldwin effect uniformly across the Boolean and the continuous
problems.

For every problem, method and generation we have two numbers on the *same*
training rows: the error of the evolved representation on its own
(raw_train_mse, the innate behaviour) and the error after the lifetime learner
is fitted (train_mse, the learned behaviour).  Dividing by the variance of the
target puts both on the R^2 scale, so Boolean and continuous problems can be
compared directly.

Two hypotheses are then separable:
  A  genetic assimilation  : innate R^2 rises and the gap to learned R^2 closes
  B  evolving learnability : learned R^2 rises while innate R^2 stays flat or
                             falls, so the gap widens
"""
import glob, json, os, sys
import numpy as np
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import RESULTS as RES
from benchmarks import NGUYEN, load_continuous, load_boolean

BOOL = [f"parity{k}" for k in range(1, 7)] + ["mux6"]
CONT = ["nguyen11", "nguyen8"]
PROBS = BOOL + CONT
METHODS = ["gp", "lr", "ridge", "tree", "rf", "gb", "mlp"]

_var = {}


def var_train(problem, seed):
    """Variance of the training target, recomputed deterministically."""
    key = (problem, seed)
    if key not in _var:
        if problem in NGUYEN:
            X, y = load_continuous(problem, n_points=1000, seed=seed)
        else:
            X, y = load_boolean(problem, n_bits=8, seed=seed)
        _, _, ytr, _ = train_test_split(X, y, test_size=0.3, random_state=seed)
        _var[key] = float(np.var(ytr))
    return _var[key]


def trajectories(problem, method):
    """Innate and learned R^2 per generation, averaged over seeds."""
    innate, learned = [], []
    for f in sorted(glob.glob(f"{RES}/{problem}/{method}/seed*.json")):
        seed = int(os.path.basename(f)[4:-5])
        v = var_train(problem, seed)
        log = json.load(open(f))["log"]
        innate.append([1 - g["raw_train_mse"] / v for g in log])
        learned.append([1 - g["train_mse"] / v for g in log])
    if not innate:
        return None, None
    return np.array(innate), np.array(learned)


def summarise(problem, method, tol=0.02):
    I, L = trajectories(problem, method)
    if I is None:
        return None
    i, l = np.clip(I, -2, 1).mean(0), np.clip(L, -2, 1).mean(0)
    gap0, gap1 = l[0] - i[0], l[-1] - i[-1]
    d_in, d_le = i[-1] - i[0], l[-1] - l[0]
    if l[-1] < 0.5:
        verdict = "khong giai duoc"
    elif gap1 < tol:
        verdict = "dong hoa di truyen"
    elif gap1 > gap0 + tol:
        verdict = "tien hoa tinh hoc duoc"
    elif d_in < -tol:
        verdict = "bo roi hanh vi bam sinh"
    else:
        verdict = "van phu thuoc hoc"
    return dict(innate0=i[0], innate1=i[-1], learned0=l[0], learned1=l[-1],
                d_innate=d_in, d_learned=d_le, gap0=gap0, gap1=gap1,
                verdict=verdict)


def main():
    print("Baldwin, ca hai mien. R^2 tren tap huan luyen, trung binh 30 run.")
    print("innate = bieu dien don doc (truoc khi hoc); learned = sau khi hoc.")
    print("Gia tri bi chan duoi tai -2 de bang doc duoc.\n")
    hdr = (f"{'problem':10s}{'method':7s}{'inn0':>7s}{'inn1':>7s}{'d_inn':>8s}"
           f"{'lrn0':>7s}{'lrn1':>7s}{'gap0':>7s}{'gap1':>7s}  ket luan")
    print(hdr); print("-" * len(hdr))
    counts = {}
    for p in PROBS:
        for m in METHODS:
            c = summarise(p, m)
            if c is None:
                continue
            counts[c["verdict"]] = counts.get(c["verdict"], 0) + 1
            print(f"{p:10s}{m:7s}{c['innate0']:7.3f}{c['innate1']:7.3f}"
                  f"{c['d_innate']:+8.3f}{c['learned0']:7.3f}{c['learned1']:7.3f}"
                  f"{c['gap0']:7.3f}{c['gap1']:7.3f}  {c['verdict']}")
        print()
    print("Tong ket:", {k: v for k, v in sorted(counts.items(), key=lambda t: -t[1])})


if __name__ == "__main__":
    main()
