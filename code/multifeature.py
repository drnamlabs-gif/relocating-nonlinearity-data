# Dr. Nam H. Le. drnamlabs.com
"""E2 (revision, R1.2): d-feature generalisation of the LaSER arrangement.

Individual = list of d trees; the learner is fitted on the d-column
semantic matrix with k-fold CV, exactly as in the single-feature case.
Node budget is split across trees (ceil(30/d) per tree) so the total
expressive budget matches the d=1 experiments.

Usage:
  python multifeature.py --problem parity4 --method tree2 --d 2 --seed 0
  python multifeature.py --sweep   (runs the full E2 design, 4 workers)
"""
import argparse, itertools, json, math, os, random, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import r2_score
from deap import base, creator, tools, gp

from paths import RESULTS
from benchmarks import load_boolean, fourier_degree, estimate_onl
from gpcore import make_pset, semantics
from learners import make_learner

CLIP = 1e12


def build_multi_toolbox(pset, seed, d, max_nodes_total=30,
                        init_min=1, init_max=5, tournsize=3):
    random.seed(seed)
    np.random.seed(seed)
    per_tree = max(5, math.ceil(max_nodes_total / d))

    if not hasattr(creator, "FitnessMin"):
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "MultiIndividual"):
        creator.create("MultiIndividual", list, fitness=creator.FitnessMin)

    tb = base.Toolbox()
    tb.register("expr", gp.genHalfAndHalf, pset=pset, min_=init_min, max_=init_max)

    def draw_tree():
        for _ in range(200):                 # budget-respecting initialisation
            t = gp.PrimitiveTree(tb.expr())
            if len(t) <= per_tree:
                return t
        return gp.PrimitiveTree(tb.expr()[:1])

    def init_ind():
        return creator.MultiIndividual([draw_tree() for _ in range(d)])

    tb.register("individual", init_ind)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("compile", gp.compile, pset=pset)
    tb.register("select", tools.selTournament, tournsize=tournsize)

    limit = gp.staticLimit(key=len, max_value=per_tree)
    cx = limit(gp.cxOnePoint)
    mut = limit(lambda ind: gp.mutUniform(ind, expr=tb.expr, pset=pset))

    def mate(a, b):
        g = random.randrange(d)
        a[g], b[g] = cx(a[g], b[g])
        return a, b

    def mutate(a):
        g = random.randrange(d)
        a[g], = mut(a[g])
        return (a,)

    tb.register("mate", mate)
    tb.register("mutate", mutate)
    return tb, per_tree


def multi_semantics(tb, ind, X):
    cols = [semantics(tb.compile(expr=t), X) for t in ind]
    return np.column_stack(cols)


class MultiLaserFitness:
    def __init__(self, X, y, tb, learner, n_folds=3, seed=0):
        self.X, self.y, self.tb = X, y, tb
        self.learner, self.seed = learner, seed
        self.kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        self.cache = {}
        self.n_eval = self.n_hit = 0

    def __call__(self, ind):
        S = multi_semantics(self.tb, ind, self.X)
        key = hash(np.round(S, 10).tobytes())
        if key in self.cache:
            self.n_hit += 1
            return self.cache[key]
        self.n_eval += 1
        if np.all(S.std(axis=0) < 1e-12):
            val = float(np.mean((self.y - self.y.mean()) ** 2))
        else:
            errs = []
            for tr, te in self.kf.split(S):
                m = make_learner(self.learner, self.seed)
                try:
                    m.fit(S[tr], self.y[tr])
                    errs.append(np.mean((m.predict(S[te]) - self.y[te]) ** 2))
                except Exception:
                    errs.append(np.inf)
            cv = float(np.mean(errs))
            val = cv if np.isfinite(cv) else 1e18
        self.cache[key] = val
        return val


def run(problem, method, d, seed, ngen=100, pop_size=100, n_bits=8,
        out=RESULTS):
    t0 = time.time()
    X, y = load_boolean(problem, n_bits=n_bits, seed=seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3,
                                          random_state=seed)
    probe_X = np.array(list(itertools.product([-1.0, 1.0], repeat=n_bits)))

    pset = make_pset(X.shape[1], "boolean")
    tb, per_tree = build_multi_toolbox(pset, seed, d)
    fit = MultiLaserFitness(Xtr, ytr, tb, method, seed=seed)

    popu = tb.population(pop_size)
    for ind in popu:
        ind.fitness.values = (fit(ind),)
    best = min(popu, key=lambda i: i.fitness.values[0])

    for gen in range(ngen):
        off = tb.select(popu, len(popu))
        off = [creator.MultiIndividual([gp.PrimitiveTree(t) for t in i])
               for i in off]
        for i in range(1, len(off), 2):
            if random.random() < 0.8:
                tb.mate(off[i - 1], off[i])
        for i in range(len(off)):
            if random.random() < 0.2:
                tb.mutate(off[i])
        for ind in off:
            ind.fitness.values = (fit(ind),)
        off[0] = creator.MultiIndividual([gp.PrimitiveTree(t) for t in best])
        off[0].fitness.values = best.fitness.values
        popu = off
        b = min(popu, key=lambda i: i.fitness.values[0])
        if b.fitness.values[0] < best.fitness.values[0]:
            best = b

    # final evaluation
    S_tr = multi_semantics(tb, best, Xtr)
    S_te = multi_semantics(tb, best, Xte)
    m = make_learner(method, seed)
    m.fit(S_tr, ytr)
    pred = m.predict(S_te)
    test_mse = float(np.mean((pred - yte) ** 2))
    test_acc = float(np.mean(np.sign(pred) == yte))
    S_probe = multi_semantics(tb, best, probe_X)
    onls = [int(fourier_degree(n_bits, S_probe[:, j])) for j in range(d)]

    rec = {"problem": problem, "method": method, "d": d, "seed": seed,
           "per_tree_nodes": per_tree,
           "test_mse": test_mse, "test_r2": float(r2_score(yte, pred)),
           "test_acc": test_acc,
           "onl_per_feature": onls, "onl_max": max(onls),
           "nodes": [len(t) for t in best],
           "exprs": [str(t) for t in best],
           "evals": fit.n_eval, "cache_hits": fit.n_hit,
           "seconds": round(time.time() - t0, 2)}
    dest = os.path.join(out, f"{problem}_d{d}", method)
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, f"seed{seed}.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    return rec


def _job(a):
    problem, method, d, seed = a
    dest = os.path.join(RESULTS, f"{problem}_d{d}", method,
                        f"seed{seed}.json")
    if os.path.exists(dest):
        return "skip"
    r = run(problem, method, d, seed)
    return f"{problem} d{d} {method} s{seed}: acc={r['test_acc']:.2f} onl={r['onl_per_feature']}"


DESIGN = ([("parity4", m, dd) for m in ("lr", "tree2", "tree")
           for dd in (1, 2)] +
          [("parity6", m, dd) for m in ("tree2", "tree3", "tree")
           for dd in (1, 2, 3)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem")
    ap.add_argument("--method")
    ap.add_argument("--d", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.sweep:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        jobs = [(p, m, dd, s) for (p, m, dd) in DESIGN
                for s in range(a.seeds)]
        print(len(jobs), "jobs on", a.workers, "workers", flush=True)
        t0, done = time.time(), 0
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(_job, j) for j in jobs]
            for f in as_completed(futs):
                done += 1
                if done % 25 == 0 or done == len(jobs):
                    el = time.time() - t0
                    print(f"{done}/{len(jobs)} elapsed {el/60:.1f}m",
                          flush=True)
        print("done", flush=True)
    else:
        r = run(a.problem, a.method, a.d, a.seed)
        print(json.dumps({k: r[k] for k in
                          ("test_acc", "onl_per_feature", "nodes",
                           "seconds")}))


if __name__ == "__main__":
    main()
