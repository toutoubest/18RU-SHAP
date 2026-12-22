"""Simulation data generator shared by all experiments: clean Gaussian background with AR(1) or block correlation,
contamination (`contamination.contaminate`), then MCAR or MAR missingness, plus fixed evaluation points."""
import numpy as np

from .data_generation import make_cov, sample_gaussian
from .contamination import contaminate
from .missingness import apply_missing


def gen(S, rep, seed):
    """Clean Gaussian (or t) background, contaminated + missing; fixed evaluation points per setting."""
    p, n = S["p"], S["n"]
    mu0, S0 = np.zeros(p), make_cov(p, S.get("rho", 0.5), S.get("dep", "ar1"))
    Xe = sample_gaussian(np.random.default_rng([seed, 999]), S.get("n_eval", 10), mu0, S0)
    a, b, c, d = np.random.SeedSequence([seed, rep]).spawn(4)
    X = sample_gaussian(np.random.default_rng(a), n, mu0, S0)
    X, cm, rm = contaminate(np.random.default_rng(b), X, mu0, np.ones(p), S.get("eps", 0.0), S.get("kind", "cellwise"),
                            S.get("gamma", 3.0), S.get("sign", "symmetric"), 0.5)
    X, _ = apply_missing(np.random.default_rng(c), X, S.get("miss", 0.1), S.get("mech", "mcar"))
    return X, Xe, mu0, S0, cm, rm, d
