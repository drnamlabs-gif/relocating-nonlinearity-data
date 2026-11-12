"""Lifetime learners and the LaSER fitness function.

The learner f maps the evolved semantic g(x) (a single scalar feature) to the
target.  Fitness is the k-fold cross-validated error of f on that feature, so
every learner is scored on held-out data.  The original code fitted f on the
training semantics and scored it on the *same* rows; a decision tree or a
forest can interpolate any 1-D feature there, which drives training error to
~0 for essentially every individual and leaves selection with no signal.
"""
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold

LEARNERS = ["lr", "ridge", "tree", "rf", "gb", "mlp"]


def make_learner(name, seed=0):
    if name == "lr":
        return LinearRegression()
    if name == "ridge":
        return Ridge(alpha=1.0)
    if name == "tree":
        return DecisionTreeRegressor(random_state=seed)
    if name == "tree2":
        return DecisionTreeRegressor(max_depth=2, random_state=seed)
    if name == "tree3":
        return DecisionTreeRegressor(max_depth=3, random_state=seed)
    if name == "rf":
        return RandomForestRegressor(n_estimators=20, random_state=seed, n_jobs=1)
    if name == "gb":
        return GradientBoostingRegressor(n_estimators=50, random_state=seed)
    if name == "mlp":
        # one hidden layer of 50 units, as the GPTP-2025 text describes
        return MLPRegressor(hidden_layer_sizes=(50,), max_iter=300,
                            early_stopping=True, random_state=seed)
    raise ValueError(name)


def _degenerate(s):
    return np.std(s) < 1e-12


class LaserFitness:
    """Callable fitness: CV error of learner f fitted on the semantic of g.

    Memoises on the semantic vector, not on the tree, so syntactically
    different individuals with identical behaviour cost one evaluation.
    """

    def __init__(self, X, y, compile_fn, learner="lr", n_folds=3, seed=0,
                 baseline=False):
        self.X, self.y = X, y
        self.compile = compile_fn
        self.learner = learner
        self.baseline = baseline          # True -> plain GP, no learner at all
        self.seed = seed
        self.kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        self.cache = {}
        self.n_eval = 0
        self.n_hit = 0

    # ---- semantics -------------------------------------------------------
    def semantic(self, individual):
        from gpcore import semantics
        return semantics(self.compile(expr=individual), self.X)

    # ---- fitness ---------------------------------------------------------
    def __call__(self, individual):
        s = self.semantic(individual)
        key = hash(np.round(s, 10).tobytes())
        if key in self.cache:
            self.n_hit += 1
            return self.cache[key]
        self.n_eval += 1

        raw_mse = float(np.mean((s - self.y) ** 2))

        if self.baseline:
            val = (raw_mse, raw_mse)
        elif _degenerate(s):
            # a constant feature carries no information; score it as the
            # best constant predictor rather than letting a learner cheat
            const = float(np.mean((self.y - np.mean(self.y)) ** 2))
            val = (const, raw_mse)
        else:
            S = s.reshape(-1, 1)
            errs = []
            for tr, te in self.kf.split(S):
                m = make_learner(self.learner, self.seed)
                try:
                    m.fit(S[tr], self.y[tr])
                    p = m.predict(S[te])
                    errs.append(np.mean((p - self.y[te]) ** 2))
                except Exception:
                    errs.append(np.inf)
            cv = float(np.mean(errs))
            val = (cv if np.isfinite(cv) else 1e18, raw_mse)

        self.cache[key] = val
        return val


def fit_final(learner, s_train, y_train, seed=0):
    """Fit the learner once on the full training semantic (used for reporting
    test performance of the best individual)."""
    m = make_learner(learner, seed)
    m.fit(s_train.reshape(-1, 1), y_train)
    return m
