# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""E5 direct baselines: every learner fitted straight on the raw inputs, plus a
polynomial at the order a cross-validated polynomial ladder picks (the
regressor that 'knows the order'). Same splits, scaling and seeds as
srbench_run.py, so f(x) and f(g(x)) are compared cell by cell. Also times
the probe (polynomial ladder + learner ladder), the cost R2.1 asks about.

Usage: python srbench_direct.py --seeds 30
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score

from paths import RESULTS
from learners import make_learner
from srbench_run import DATASETS, load_srbench, split_scale

LEARNERS = ["lr", "tree", "rf", "gb", "mlp"]


def poly_model(deg):
    return make_pipeline(PolynomialFeatures(deg), StandardScaler(),
                         RidgeCV(alphas=np.logspace(-6, 3, 10)))


def cv_poly_degree(X, y, seed, max_deg=6):
    """Order estimate for noisy data: degree with the best held-out R2."""
    kf = KFold(5, shuffle=True, random_state=seed)
    best, best_d, curve = -np.inf, 1, []
    for d in range(1, max_deg + 1):
        if PolynomialFeatures(d).fit(X[:2]).n_output_features_ > 0.64 * len(X):
            break
        s = float(np.mean(cross_val_score(poly_model(d), X, y, cv=kf,
                                          scoring="r2")))
        curve.append(round(s, 4))
        if s > best:
            best, best_d = s, d
    return best_d, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    a = ap.parse_args()
    out = os.path.join(RESULTS, "srbench_direct")
    os.makedirs(out, exist_ok=True)
    for ds in a.datasets:
        X, y = load_srbench(ds)
        for seed in range(a.seeds):
            dest = os.path.join(out, f"{ds}_seed{seed}.json")
            if os.path.exists(dest):
                continue
            Xtr, Xte, ytr, yte = split_scale(X, y, seed)
            rec = {"dataset": ds, "seed": seed}
            t0 = time.time()
            deg, curve = cv_poly_degree(Xtr, ytr, seed)
            rec["poly_probe_seconds"] = round(time.time() - t0, 3)
            rec["poly_degree"], rec["poly_cv_curve"] = deg, curve
            m = poly_model(deg).fit(Xtr, ytr)
            rec["r2_poly"] = float(r2_score(yte, m.predict(Xte)))
            t1 = time.time()
            for ln in LEARNERS:
                m = make_learner(ln, seed).fit(Xtr, ytr)
                rec[f"r2_{ln}"] = float(r2_score(yte, m.predict(Xte)))
            rec["ladder_seconds"] = round(time.time() - t1, 3)
            with open(dest, "w") as fh:
                json.dump(rec, fh, indent=1)
        print(ds, "done", flush=True)


if __name__ == "__main__":
    main()
