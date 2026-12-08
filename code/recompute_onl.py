# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""ONL of evolved features on measured data, by Definition 1 applied to the
program itself (round-2 revision, R2).

The target of a measured dataset is noisy and its order can only be estimated
(cross-validated degree, srbench_direct.py). The evolved program g is a known,
noise-free expression, so Definition 1 applies to it directly:
  * probe: 20,000 points drawn from the input distribution, by resampling the
    (standardised) training rows of that run's split and adding N(0, 0.1^2)
    jitter to every input with more than 10 distinct training values; inputs
    with 10 or fewer stay on their support (finite domain, as on the cube);
    fixed per seed;
  * the polynomial is fitted over the inputs g actually uses (its order in the
    others is zero), each rescaled affinely to [-1, 1] for conditioning (an
    affine map moves no order);
  * order = least degree whose least-squares fit reaches relative squared error
    below eps, read at eps = 1e-4 (the paper's convention) and 1e-2; degrees
    up to 10; if a degree needs more than MAX_TERMS coefficients the order is
    recorded as unidentifiable (11).

Writes results/srbench_onl/{dataset}/{method}_d{d}/seed{s}.json.
Usage: python recompute_onl.py [--workers 12]
"""
import argparse, glob, json, os, re, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from deap import gp
from sklearn.preprocessing import PolynomialFeatures

from paths import RESULTS
from gpcore import make_pset, semantics
from srbench_run import load_srbench, split_scale

N_PROBE, JITTER, MAX_DEG, MAX_TERMS = 20000, 0.1, 10, 2000
DISCRETE_MAX = 10
EPS = (1e-4, 1e-2)
UNIDENT = MAX_DEG + 1


def probe_points(Xtr, seed):
    """Resample training rows; jitter only inputs with more than
    DISCRETE_MAX distinct training values. Discrete inputs stay on their
    support, so on them the domain of g is finite, as on the Boolean cube."""
    rng = np.random.RandomState(1000 + seed)
    idx = rng.randint(0, len(Xtr), N_PROBE)
    cont = np.array([len(np.unique(Xtr[:, j])) > DISCRETE_MAX
                     for j in range(Xtr.shape[1])], dtype=float)
    noise = rng.normal(0.0, JITTER, (N_PROBE, Xtr.shape[1]))
    return Xtr[idx] + noise * cont


def onl_of(values, Z, eps_list):
    """Least degree reaching relative squared error < eps, for each eps."""
    out = {e: UNIDENT for e in eps_list}
    var = np.var(values)
    if var < 1e-15 or Z.shape[1] == 0:
        return {e: 0 for e in eps_list}
    lo, hi = Z.min(0), Z.max(0)
    Z = 2 * (Z - lo) / np.where(hi > lo, hi - lo, 1.0) - 1
    pending = sorted(eps_list)
    for deg in range(1, MAX_DEG + 1):
        pf = PolynomialFeatures(deg)
        if pf.fit(Z[:2]).n_output_features_ > MAX_TERMS:
            break
        A = pf.transform(Z)
        coef, *_ = np.linalg.lstsq(A, values, rcond=None)
        rel = float(np.mean((A @ coef - values) ** 2) / var)
        for e in list(pending):
            if rel < e:
                out[e] = deg
                pending.remove(e)
        if not pending:
            break
    return out


_cache = {}


def context(dataset, seed):
    key = (dataset, seed)
    if key not in _cache:
        X, y = load_srbench(dataset)
        Xtr, _, _, _ = split_scale(X, y, seed)
        _cache.clear()
        _cache[key] = (probe_points(Xtr, seed), X.shape[1])
    return _cache[key]


def one(path):
    r = json.load(open(path))
    sub = path.split(os.sep)[-4]                 # srbench | srbench_aq
    dest = path.replace(os.sep + sub + os.sep, os.sep + sub + "_onl" + os.sep)
    if os.path.exists(dest):
        return None
    P, p = context(r["dataset"], r["seed"])
    pset = make_pset(p, "continuous" if r.get("division", "protected") ==
                     "protected" else "continuous_aq")
    feats = []
    for e in r["exprs"]:
        used = sorted({int(v) for v in re.findall(r"\bx(\d+)\b", e)})
        f = gp.compile(gp.PrimitiveTree.from_string(e, pset), pset)
        s = semantics(f, P)
        o = onl_of(s, P[:, used], EPS)
        feats.append({"n_vars": len(used),
                      "onl_1e-4": o[1e-4], "onl_1e-2": o[1e-2]})
    rec = {k: r[k] for k in ("dataset", "method", "d", "seed", "test_r2")}
    rec["features"] = feats
    rec["onl_max_1e-4"] = max(f["onl_1e-4"] for f in feats)
    rec["onl_max_1e-2"] = max(f["onl_1e-2"] for f in feats)
    rec["probe"] = {"n": N_PROBE, "jitter_sd": JITTER, "discrete_max": DISCRETE_MAX, "max_deg": MAX_DEG,
                    "max_terms": MAX_TERMS}
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    json.dump(rec, open(dest, "w"), indent=1)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--set", default="srbench_aq")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(RESULTS, a.set, "*", "*",
                                          "seed*.json")))
    files.sort(key=lambda f: (f.split(os.sep)[-3], f.split(os.sep)[-1]))
    if a.limit:
        files = files[:a.limit]
    if a.workers <= 1:
        for f in files:
            one(f)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers) as ex:
            for i, _ in enumerate(ex.map(one, files, chunksize=20)):
                if (i + 1) % 500 == 0:
                    print(i + 1, "/", len(files), flush=True)
    print("done", len(files))


if __name__ == "__main__":
    main()
