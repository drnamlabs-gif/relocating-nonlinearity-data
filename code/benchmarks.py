"""Benchmark definitions + order-of-nonlinearity (ONL) estimation.

Two domains:
  * continuous  -- Nguyen suite, defined exactly as used in the GPTP-2025 runs
  * boolean     -- Parity_k over n bits in +/-1 encoding

For boolean inputs the ONL estimator below returns the *exact* Fourier
(Walsh-Hadamard) degree of the target, because on {-1,+1}^n the monomials of
degree <= d span precisely the multilinear terms of degree <= d (x_i^2 == 1).
That makes the boolean domain the mathematically clean instrument for the
order-of-nonlinearity argument.
"""
import itertools
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

# --------------------------------------------------------------------------
# Continuous benchmarks -- verbatim from nguyen.py / laser.py of the original
# GPTP-2025 code, so that ONL is measured on the functions actually regressed.
# --------------------------------------------------------------------------
NGUYEN = {
    "nguyen1":  (lambda X: X[:, 0]**3 + X[:, 0]**2 + X[:, 0], 1, (-1, 1)),
    "nguyen2":  (lambda X: X[:, 0]**4 + X[:, 0]**3 + X[:, 0]**2 + X[:, 0], 1, (-1, 1)),
    "nguyen3":  (lambda X: X[:, 0]**5 + X[:, 0]**4 + X[:, 0]**3 + X[:, 0]**2 + X[:, 0], 1, (-1, 1)),
    "nguyen4":  (lambda X: X[:, 0]**6 + X[:, 0]**5 + X[:, 0]**4 + X[:, 0]**3 + X[:, 0]**2 + X[:, 0], 1, (-1, 1)),
    "nguyen5":  (lambda X: np.sin(X[:, 0]**2) * np.cos(X[:, 0]) - 1, 1, (-1, 1)),
    "nguyen6":  (lambda X: np.sin(X[:, 0]) + np.sin(X[:, 0] + X[:, 0]**2), 1, (-1, 1)),
    "nguyen7":  (lambda X: np.log(X[:, 0] + 1) + np.log(X[:, 0]**2 + 1), 1, (0, 2)),
    "nguyen8":  (lambda X: np.sqrt(X[:, 0]), 1, (0, 1)),
    "nguyen9":  (lambda X: np.sin(X[:, 0]) + np.sin(X[:, 1]**2), 2, (-1, 1)),
    "nguyen10": (lambda X: 2 * np.sin(X[:, 0]) * np.cos(X[:, 1]), 2, (-1, 1)),
    "nguyen11": (lambda X: X[:, 0] * X[:, 1], 2, (-1, 1)),
    "nguyen12": (lambda X: X[:, 0]**4 - X[:, 0]**3 + 0.5 * X[:, 1]**2 - X[:, 1], 2, (-1, 1)),
}


def load_continuous(name, n_points=1000, seed=42):
    f, dim, (lo, hi) = NGUYEN[name]
    rng = np.random.default_rng(seed)
    X = rng.uniform(lo, hi, size=(n_points, dim))
    return X, f(X)


# --------------------------------------------------------------------------
# Real-world regression datasets (UCI), for the diagnostic-recipe case study
# --------------------------------------------------------------------------
REAL = {
    "airfoil": "airfoil_self_noise.dat",       # 1503 x (5 features + y)
    "yacht": "yacht_hydrodynamics.data",       # 308 x (6 features + y)
}


def load_real(name):
    """UCI dataset as (X, y). Features are standardised (an affine map per
    feature, so no order of nonlinearity is added or removed); the target is
    left untouched. The train/test split is made per seed by the caller."""
    import os
    from sklearn.preprocessing import StandardScaler
    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data_real")
    M = np.loadtxt(os.path.join(base, REAL[name]))
    X, y = M[:, :-1], M[:, -1]
    return StandardScaler().fit_transform(X), y


# --------------------------------------------------------------------------
# Boolean benchmarks
# --------------------------------------------------------------------------
def parity_k(X, k):
    """Parity of the first k bits, +/-1 encoded. Fourier degree is exactly k."""
    return np.prod(X[:, :k], axis=1)


def multiplexer6(X):
    """6-MUX: 2 address bits select one of 4 data bits. Not symmetric, so it
    admits no degree-1 sufficient statistic -- the control condition."""
    a = (X[:, 0] > 0).astype(int) * 2 + (X[:, 1] > 0).astype(int)
    data = X[:, 2:6]
    return data[np.arange(len(X)), a]


def multiplexer11(X):
    """11-MUX: 3 address bits select one of 8 data bits. Asymmetric control
    at a larger scale than 6-MUX (requires n_bits = 11)."""
    a = ((X[:, 0] > 0).astype(int) * 4 + (X[:, 1] > 0).astype(int) * 2
         + (X[:, 2] > 0).astype(int))
    data = X[:, 3:11]
    return data[np.arange(len(X)), a]


_JUNTA_CACHE = {}


def junta_table(k=4, idx=0):
    """The idx-th acceptable random k-junta truth table (deterministic).

    A table (length 2**k, +/-1 valued, canonical order of
    itertools.product([-1,1], repeat=k)) is acceptable iff
      * its exact Fourier degree equals k   (same ONL as PAR_k), and
      * it is NOT symmetric in its k inputs (no low-order sufficient
        statistic by symmetry; Proposition prop:symmetric does not apply).
    This gives matched pairs for the dissociation experiment: identical
    order of nonlinearity, but relocation now needs an arbitrary 2**k-entry
    table rather than parity's fixed alternating map (prop:junta)."""
    key = (k, idx)
    if key in _JUNTA_CACHE:
        return _JUNTA_CACHE[key]
    rng = np.random.default_rng(777)
    weights = np.array([bin(i).count("1") for i in range(2 ** k)])
    found = -1
    while True:
        table = rng.choice([-1.0, 1.0], size=2 ** k)
        if fourier_degree(k, table) != k:
            continue
        symmetric = all(len(set(table[weights == w])) == 1
                        for w in range(k + 1))
        if symmetric:
            continue
        found += 1
        if found == idx:
            _JUNTA_CACHE[key] = table
            return table


def junta_k(X, k=4, idx=0):
    """Evaluate the idx-th random k-junta on the first k bits of X."""
    table = junta_table(k, idx)
    bits = (X[:, :k] > 0).astype(int)
    pos = bits @ (2 ** np.arange(k - 1, -1, -1))
    # canonical order of product([-1,1],repeat=k): -1 first => bit 0 means -1
    return table[pos]


def load_boolean(name, n_bits=8, seed=42):
    """Full truth table over n_bits, +/-1 encoded, rows shuffled."""
    X = np.array(list(itertools.product([-1.0, 1.0], repeat=n_bits)))
    rng = np.random.default_rng(seed)
    rng.shuffle(X)
    if name.startswith("parity"):
        y = parity_k(X, int(name[6:]))
    elif name == "mux6":
        y = multiplexer6(X)
    elif name == "mux11":
        y = multiplexer11(X)
    elif name.startswith("junta"):
        # name format: junta{k}_{idx}, e.g. junta4_0
        spec = name[5:]
        k, idx = spec.split("_")
        y = junta_k(X, int(k), int(idx))
    else:
        raise ValueError(name)
    return X, y


# --------------------------------------------------------------------------
# Order of nonlinearity
# --------------------------------------------------------------------------
def estimate_onl(X, y, max_deg=12, rel_thresh=1e-4):
    """Smallest polynomial degree whose OLS fit explains y to within
    rel_thresh of the target variance. Threshold is *relative* so that the
    measure is scale-free (the original code used an absolute 1e-4, which
    makes large-amplitude targets look artificially nonlinear)."""
    var = np.var(y)
    if var < 1e-15:
        return 0
    for deg in range(1, max_deg + 1):
        Xp = PolynomialFeatures(degree=deg).fit_transform(X)
        if Xp.shape[1] > 0.9 * len(X):      # not enough rows to identify
            return max_deg + 1
        pred = LinearRegression().fit(Xp, y).predict(Xp)
        if mean_squared_error(y, pred) / var < rel_thresh:
            return deg
    return max_deg + 1


def fourier_degree(n_bits, f_values, tol=1e-9):
    """Exact Fourier (Walsh-Hadamard) degree of a boolean function.

    f_values must be the truth table in canonical order, i.e. the order
    produced by itertools.product([-1.0, 1.0], repeat=n_bits).  Returns
    max{|S| : fhat(S) != 0}, which is the exact order of nonlinearity.
    """
    a = np.asarray(f_values, dtype=float).copy()
    assert a.size == 2 ** n_bits
    h = 1                                   # fast Walsh-Hadamard transform
    while h < a.size:
        for i in range(0, a.size, h * 2):
            x = a[i:i + h].copy()
            y = a[i + h:i + 2 * h].copy()
            a[i:i + h] = x + y
            a[i + h:i + 2 * h] = x - y
        h *= 2
    a /= a.size
    idx = np.nonzero(np.abs(a) > tol)[0]
    if idx.size == 0:
        return 0
    return int(max(bin(int(i)).count("1") for i in idx))


def fourier_spectrum(n_bits, f_values):
    """Weight of the Fourier spectrum at each level 0..n_bits (sums to 1 for
    a +/-1-valued function).  Shows *where* a target's nonlinearity lives."""
    a = np.asarray(f_values, dtype=float).copy()
    h = 1
    while h < a.size:
        for i in range(0, a.size, h * 2):
            x = a[i:i + h].copy()
            y = a[i + h:i + 2 * h].copy()
            a[i:i + h] = x + y
            a[i + h:i + 2 * h] = x - y
        h *= 2
    a /= a.size
    levels = np.zeros(n_bits + 1)
    for i, c in enumerate(a):
        levels[bin(i).count("1")] += c ** 2
    return levels


# --------------------------------------------------------------------------
# Decomposable order of nonlinearity
# --------------------------------------------------------------------------
def decomposable_onl(X, y, max_deg=6, r2_thresh=0.99, seed=0):
    """Smallest degree d such that the target is (approximately) a univariate
    function of a single degree-d feature, i.e.

        y ~= f( w . phi_d(x) )        for some scalar map f.

    This is the order of nonlinearity that the *representation* must supply
    under LaSER: a univariate lifetime learner can absorb everything above it.
    Estimated by fitting a single-index model -- a network whose first hidden
    layer is one unit, so all information must pass through one scalar.
    """
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed)
    for d in range(1, max_deg + 1):
        pf = PolynomialFeatures(degree=d, include_bias=False)
        Ztr, Zte = pf.fit_transform(Xtr), pf.transform(Xte)
        if Ztr.shape[1] > 0.9 * len(Ztr):
            return max_deg + 1
        best = -np.inf
        for s in range(3):                       # a few restarts: the 1-unit
            m = make_pipeline(                   # bottleneck is a hard fit
                StandardScaler(),
                MLPRegressor(hidden_layer_sizes=(1, 64, 64), max_iter=4000,
                             random_state=seed + s, learning_rate_init=3e-3))
            m.fit(Ztr, ytr)
            best = max(best, r2_score(yte, m.predict(Zte)))
            if best >= r2_thresh:
                break
        if best >= r2_thresh:
            return d
    return max_deg + 1


def offloadable_nonlinearity(X, y, n_bits=None, y_canonical=None, **kw):
    """Delta = ONL(target) - ONL_decomposable(target).

    Delta is the amount of nonlinearity LaSER can move out of the evolved
    representation and into the lifetime learner.  Delta ~ 0 predicts that a
    linear learner (Keijzer scaling) is already sufficient; large Delta
    predicts that nonlinear learners will win.
    """
    if n_bits is not None and y_canonical is not None:
        onl = fourier_degree(n_bits, y_canonical)
    else:
        onl = estimate_onl(X, y)
    dec = decomposable_onl(X, y, **kw)
    return onl, dec, onl - dec
