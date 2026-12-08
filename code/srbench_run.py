# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""E4/E5 (round-2 revision, R2.1 + R2.4): learner pipelines on SRBench data.

Engine (a): the d-tree genome of multifeature.py on the continuous primitive
set, with epsilon-lexicase selection on per-case out-of-fold errors and
elitism on mean CV MSE. Every learner is fitted on the d semantic columns
under k-fold CV, exactly as in the single-feature arrangement; with the
linear learner this is GP with linear scaling over d features (the FEAT /
multi-tree feature-construction family).

Data: SRBench black-box regression sets via PMLB (cached in data_srbench/).
Inputs standardised on the training split; the target is standardised on the
training split too, so every learner (and the MLP in particular) sees a unit
scale target; R2 and NMSE are reported, both scale free.

Usage:
  python srbench_run.py --dataset 557_analcatdata_apnea1 --method rf --d 4 --seed 0
"""
import argparse, json, math, os, random, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from deap import gp, creator

from paths import ROOT, RESULTS
from benchmarks import estimate_onl
from gpcore import make_pset
from learners import make_learner
from multifeature import build_multi_toolbox, multi_semantics

DATA = os.path.join(ROOT, "data_srbench")
MAX_ROWS = 5000

DATASETS_A = ["556_analcatdata_apnea2", "557_analcatdata_apnea1", "banana",
              "225_puma8NH", "522_pm10", "547_no2", "titanic",
              "229_pwLinear", "230_machine_cpu", "690_visualizing_galaxy"]
DATASETS_B = ["695_chatfield_4", "560_bodyfat", "1027_ESL", "529_pollen"]
DATASETS = DATASETS_A + DATASETS_B
METHODS = ["gp", "lr", "tree", "rf", "gb", "mlp"]


def load_srbench(name):
    import pmlb
    df = pmlb.fetch_data(name, local_cache_dir=DATA)
    X = df.drop(columns="target").values.astype(float)
    y = df["target"].values.astype(float)
    if len(X) > MAX_ROWS:                  # fixed subsample, same for all seeds
        idx = np.random.RandomState(0).choice(len(X), MAX_ROWS, replace=False)
        X, y = X[idx], y[idx]
    return X, y


def split_scale(X, y, seed):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3,
                                          random_state=seed)
    sx = StandardScaler().fit(Xtr)
    my, sy = ytr.mean(), ytr.std() or 1.0
    return (sx.transform(Xtr), sx.transform(Xte),
            (ytr - my) / sy, (yte - my) / sy)


class CaseFitness:
    """Out-of-fold predictions of the learner on the d semantic columns.
    Returns (mean CV MSE, per-case squared errors). method 'gp' means no
    learner: the first tree's output is the prediction (no scaling)."""

    def __init__(self, X, y, tb, method, n_folds=3, seed=0):
        self.X, self.y, self.tb, self.method, self.seed = X, y, tb, method, seed
        self.kf = list(KFold(n_folds, shuffle=True,
                             random_state=seed).split(X))
        self.cache, self.n_eval, self.n_hit = {}, 0, 0

    def __call__(self, ind):
        S = multi_semantics(self.tb, ind, self.X)
        key = hash(np.round(S, 10).tobytes())
        if key in self.cache:
            self.n_hit += 1
            return self.cache[key]
        self.n_eval += 1
        if self.method == "gp":
            p = S[:, 0]
        elif np.all(S.std(axis=0) < 1e-12):
            p = np.full(len(self.y), self.y.mean())
        else:
            p = np.empty(len(self.y))
            for tr, te in self.kf:
                m = make_learner(self.method, self.seed)
                try:
                    m.fit(S[tr], self.y[tr])
                    p[te] = m.predict(S[te])
                except Exception:
                    p[te] = 1e6
        e = np.nan_to_num((p - self.y) ** 2, nan=1e12, posinf=1e12)
        val = (float(np.mean(e)), e)
        self.cache[key] = val
        return val


def eps_lexicase(pop, errs, k, rng):
    """Semi-dynamic epsilon-lexicase (La Cava 2016): epsilon = MAD per case
    over the population."""
    E = np.vstack(errs)                               # pop x cases
    med = np.median(E, axis=0)
    eps = np.median(np.abs(E - med), axis=0)
    n_cases = E.shape[1]
    chosen = []
    for _ in range(k):
        cand = np.arange(len(pop))
        for c in rng.permutation(n_cases):
            col = E[cand, c]
            cand = cand[col <= col.min() + eps[c]]
            if len(cand) == 1:
                break
        chosen.append(pop[int(rng.choice(cand))])
    return chosen


def _cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor()


def clone(ind):
    return creator.MultiIndividual([gp.PrimitiveTree(t) for t in ind])


def result_dir(div):
    return os.path.join(RESULTS, "srbench" if div == "protected" else "srbench_aq")


def pset_domain(div):
    return "continuous" if div == "protected" else "continuous_aq"


def run(dataset, method, d, seed, ngen=100, pop_size=100, out=None, div="aq"):
    t0 = time.time()
    out = out or result_dir(div)
    X, y = load_srbench(dataset)
    Xtr, Xte, ytr, yte = split_scale(X, y, seed)
    probe = Xtr[:1000]

    pset = make_pset(X.shape[1], pset_domain(div))
    tb, per_tree = build_multi_toolbox(pset, seed, d)
    fit = CaseFitness(Xtr, ytr, tb, method, seed=seed)
    rng = np.random.RandomState(seed)

    popu = tb.population(pop_size)
    res = [fit(i) for i in popu]
    bi = int(np.argmin([r[0] for r in res]))
    best, best_f = clone(popu[bi]), res[bi][0]

    for gen in range(ngen):
        off = [clone(i) for i in
               eps_lexicase(popu, [r[1] for r in res], pop_size, rng)]
        for i in range(1, len(off), 2):
            if random.random() < 0.8:
                tb.mate(off[i - 1], off[i])
        for i in range(len(off)):
            if random.random() < 0.2:
                tb.mutate(off[i])
        off[0] = clone(best)                          # elitism
        popu = off
        res = [fit(i) for i in popu]
        bi = int(np.argmin([r[0] for r in res]))
        if res[bi][0] < best_f:
            best, best_f = clone(popu[bi]), res[bi][0]

    S_tr = multi_semantics(tb, best, Xtr)
    S_te = multi_semantics(tb, best, Xte)
    if method == "gp":
        pred = S_te[:, 0]
    else:
        m = make_learner(method, seed)
        m.fit(S_tr, ytr)
        pred = m.predict(S_te)
    trees = best[:1] if method == "gp" else best
    S_probe = multi_semantics(tb, trees, probe)
    onls = [int(estimate_onl(probe, S_probe[:, j], max_deg=10))
            for j in range(S_probe.shape[1])]

    rec = {"dataset": dataset, "method": method, "d": d, "seed": seed,
           "engine": "multitree_epslex", "division": div, "per_tree_nodes": per_tree,
           "n_train": len(Xtr), "n_test": len(Xte), "p": X.shape[1],
           "test_r2": float(r2_score(yte, pred)),
           "test_nmse": float(np.mean((pred - yte) ** 2) / np.var(yte)),
           "cv_mse_train": best_f,
           "onl_per_feature": onls, "onl_max": max(onls),
           "nodes": [len(t) for t in trees],
           "exprs": [str(t) for t in trees],
           "evals": fit.n_eval, "cache_hits": fit.n_hit,
           "seconds": round(time.time() - t0, 2),
           "host": os.uname().nodename if hasattr(os, "uname") else "",
           "cpu": _cpu_model()}
    dest = os.path.join(out, dataset, f"{method}_d{d}")
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, f"seed{seed}.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--d", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ngen", type=int, default=100)
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--out", default=None)
    ap.add_argument("--div", default="aq", choices=["aq", "protected"])
    a = ap.parse_args()
    out = a.out or result_dir(a.div)
    dest = os.path.join(out, a.dataset, f"{a.method}_d{a.d}",
                        f"seed{a.seed}.json")
    if os.path.exists(dest):
        print("skip", dest)
        return
    r = run(a.dataset, a.method, a.d, a.seed, a.ngen, a.pop, out, a.div)
    print(json.dumps({k: r[k] for k in ("dataset", "method", "d", "seed",
                                        "test_r2", "onl_per_feature",
                                        "seconds")}))


if __name__ == "__main__":
    main()
