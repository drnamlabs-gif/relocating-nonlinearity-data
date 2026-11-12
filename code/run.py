"""Run one (problem, method, seed) LaSER experiment and write a JSON record."""
import argparse, itertools, json, os, random, time, warnings
import numpy as np
warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

from paths import RESULTS
from benchmarks import (NGUYEN, REAL, load_continuous, load_boolean,
                        load_real, estimate_onl, fourier_degree)
from gpcore import make_pset, build_toolbox, var_and, semantics
from learners import LaserFitness, fit_final
from deap import tools


def load(problem, seed, n_points, n_bits):
    if problem in REAL:
        X, y = load_real(problem)
        return X, y, "continuous"
    if problem in NGUYEN:
        X, y = load_continuous(problem, n_points=n_points, seed=seed)
        return X, y, "continuous"
    X, y = load_boolean(problem, n_bits=n_bits, seed=seed)
    return X, y, "boolean"


def semantic_onl(func, domain, probe_X, n_bits):
    """Order of nonlinearity of the evolved representation itself."""
    s = semantics(func, probe_X)
    if domain == "boolean":
        return fourier_degree(n_bits, s)
    return estimate_onl(probe_X, s, max_deg=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--method", required=True, help="gp | lr | ridge | tree | rf | gb | mlp")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ngen", type=int, default=100)
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--max_nodes", type=int, default=30)
    ap.add_argument("--n_points", type=int, default=1000)
    ap.add_argument("--n_bits", type=int, default=8)
    ap.add_argument("--out", default=RESULTS)
    a = ap.parse_args()
    if a.problem == "mux11":
        a.n_bits = 11

    t0 = time.time()
    X, y, domain = load(a.problem, a.seed, a.n_points, a.n_bits)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=a.seed)

    # probe set on which the ONL of the evolved representation is measured
    if domain == "boolean":
        probe_X = np.array(list(itertools.product([-1.0, 1.0], repeat=a.n_bits)))
    else:
        probe_X = X[:400]

    pset = make_pset(X.shape[1], domain)
    tb = build_toolbox(pset, a.seed, max_nodes=a.max_nodes)

    baseline = (a.method == "gp")
    learner = "lr" if baseline else a.method
    fitness = LaserFitness(Xtr, ytr, tb.compile, learner=learner,
                           seed=a.seed, baseline=baseline)
    tb.register("evaluate", fitness)

    pop = tb.population(n=a.pop)
    for ind in pop:
        ind.fitness.values = (tb.evaluate(ind)[0],)
    hof = tools.HallOfFame(1)
    hof.update(pop)

    log = []
    for gen in range(a.ngen):
        off = var_and(pop, tb, cxpb=0.8, mutpb=0.05)
        for ind in off:
            if not ind.fitness.valid:
                ind.fitness.values = (tb.evaluate(ind)[0],)
        off = tb.select(off, len(pop) - 1)
        off.append(tb.clone(hof[0]))          # elitism, applied for real
        pop = off
        hof.update(pop)

        best = hof[0]
        bf = tb.compile(expr=best)
        s_tr, s_te = semantics(bf, Xtr), semantics(bf, Xte)
        _, raw_tr = fitness(best)

        if baseline:
            pred_tr, pred_te = s_tr, s_te
            coef, intercept = 1.0, 0.0
        else:
            m = fit_final(learner, s_tr, ytr, a.seed)
            pred_tr, pred_te = m.predict(s_tr.reshape(-1, 1)), m.predict(s_te.reshape(-1, 1))
            coef = float(np.ravel(getattr(m, "coef_", [np.nan]))[0])
            intercept = float(np.ravel(getattr(m, "intercept_", [np.nan]))[0])

        rec = dict(gen=gen,
                   fitness=float(best.fitness.values[0]),
                   raw_train_mse=float(raw_tr),
                   train_mse=float(mean_squared_error(ytr, pred_tr)),
                   test_mse=float(mean_squared_error(yte, pred_te)),
                   test_r2=float(r2_score(yte, pred_te)),
                   nodes=len(best))
        if domain == "boolean":
            rec["test_acc"] = float(np.mean(np.where(pred_te > 0, 1.0, -1.0) == yte))
            rec["raw_test_acc"] = float(np.mean(np.where(s_te > 0, 1.0, -1.0) == yte))
        log.append(rec)

    best = hof[0]
    bf = tb.compile(expr=best)
    onl_g = semantic_onl(bf, domain, probe_X, a.n_bits)
    final = dict(log[-1])
    final.update(
        problem=a.problem, method=a.method, seed=a.seed, domain=domain,
        expr=str(best), onl_semantic=int(onl_g),
        coef=coef, intercept=intercept,
        perfect_innate=bool(final["raw_train_mse"] < 1e-10),
        evals=fitness.n_eval, cache_hits=fitness.n_hit,
        seconds=round(time.time() - t0, 2),
    )

    d = os.path.join(a.out, a.problem, a.method)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"seed{a.seed}.json"), "w") as f:
        json.dump({"final": final, "log": log}, f)
    print(json.dumps({k: final[k] for k in
                      ("problem", "method", "seed", "test_r2", "test_mse",
                       "onl_semantic", "nodes", "seconds")}))


if __name__ == "__main__":
    main()
