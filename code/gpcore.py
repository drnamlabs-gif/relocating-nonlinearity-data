"""Numpy-vectorised GP engine for LaSER experiments (DEAP tree GP).

Differences from the original GPTP-2025 code, all deliberate:
  * primitives act on whole columns, so one tree evaluation is one numpy
    call instead of an n-row Python loop (~50-100x faster);
  * the *same* size limit applies to baseline GP and to every LaSER variant
    (the original gave LaSER 30 nodes and baseline GP 17);
  * elitism is actually applied (the original only recorded a hall of fame);
  * the lifetime learner is fitted under k-fold CV, so tree/forest/boosting
    learners cannot drive training error to zero for every individual and
    thereby destroy the fitness signal;
  * per-generation logs additionally carry the pre-learning (raw) error and
    the order of nonlinearity of the evolved semantic.
"""
import operator
import random
import numpy as np
from deap import base, creator, tools, gp

CLIP = 1e12


# --------------------------------------------------------------------------
# vectorised primitives
# --------------------------------------------------------------------------
def v_add(a, b): return np.add(a, b)
def v_sub(a, b): return np.subtract(a, b)
def v_mul(a, b): return np.multiply(a, b)


def v_div(a, b):
    with np.errstate(all="ignore"):
        return np.where(np.abs(b) > 1e-6, np.divide(a, b), 1.0)


def v_aq(a, b):
    """Analytic quotient a / sqrt(1 + b^2) (Ni, Drieberg and Rockett 2013):
    smooth, no poles, used for the SRBench runs."""
    with np.errstate(all="ignore"):
        return np.divide(a, np.sqrt(1.0 + np.multiply(b, b)))


def v_sin(a):
    with np.errstate(all="ignore"):
        return np.sin(a)


def v_cos(a):
    with np.errstate(all="ignore"):
        return np.cos(a)


def make_pset(n_vars, domain):
    pset = gp.PrimitiveSet("MAIN", n_vars)
    pset.renameArguments(**{f"ARG{i}": f"x{i}" for i in range(n_vars)})
    pset.addPrimitive(v_add, 2)
    pset.addPrimitive(v_sub, 2)
    pset.addPrimitive(v_mul, 2)
    if domain in ("continuous", "continuous_aq"):
        pset.addPrimitive(v_aq if domain == "continuous_aq" else v_div, 2)
        pset.addPrimitive(v_sin, 1)
        pset.addPrimitive(v_cos, 1)
        pset.addEphemeralConstant("rand101", lambda: random.uniform(-1, 1))
    else:
        # +/-1 encoding: {+,-,*} together with the constant 1 can express both
        # the degree-1 sum of bits and the degree-k product of bits, so the
        # primitive set favours neither route to the target.
        pset.addTerminal(1.0)
    return pset


def semantics(func, X):
    """Evaluate a compiled tree on every row at once. Always returns a
    finite float array of length len(X)."""
    cols = [X[:, i] for i in range(X.shape[1])]
    with np.errstate(all="ignore"):
        out = func(*cols)
    out = np.asarray(out, dtype=float)
    if out.ndim == 0:                       # tree collapsed to a constant
        out = np.full(len(X), float(out))
    out = np.nan_to_num(out, nan=0.0, posinf=CLIP, neginf=-CLIP)
    return np.clip(out, -CLIP, CLIP)


# --------------------------------------------------------------------------
# toolbox
# --------------------------------------------------------------------------
def build_toolbox(pset, seed, max_nodes=30, init_min=1, init_max=5, tournsize=3):
    random.seed(seed)
    np.random.seed(seed)

    if not hasattr(creator, "FitnessMin"):
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMin)

    tb = base.Toolbox()
    tb.register("expr", gp.genHalfAndHalf, pset=pset, min_=init_min, max_=init_max)
    tb.register("individual", tools.initIterate, creator.Individual, tb.expr)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("compile", gp.compile, pset=pset)
    tb.register("select", tools.selTournament, tournsize=tournsize)
    tb.register("mate", gp.cxOnePoint)
    tb.register("mutate", gp.mutUniform, expr=tb.expr, pset=pset)
    tb.decorate("mate", gp.staticLimit(key=len, max_value=max_nodes))
    tb.decorate("mutate", gp.staticLimit(key=len, max_value=max_nodes))
    return tb


def var_and(pop, tb, cxpb, mutpb):
    off = [tb.clone(i) for i in pop]
    for i in range(1, len(off), 2):
        if random.random() < cxpb:
            off[i - 1], off[i] = tb.mate(off[i - 1], off[i])
            del off[i - 1].fitness.values, off[i].fitness.values
    for i in range(len(off)):
        if random.random() < mutpb:
            off[i], = tb.mutate(off[i])
            del off[i].fitness.values
    return off
