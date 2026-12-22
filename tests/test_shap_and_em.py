import numpy as np

from ru_shap.data_generation import make_cov, sample_gaussian
from ru_shap.functions import make_function, PolyTrig
from ru_shap.conditional_shap import exact_shap, permutation_shap, gaussian_conditional_shap
from ru_shap.robust_utils import em_gaussian


def test_independent_linear_closed_form():
    p = 5
    rng = np.random.default_rng(1)
    mu = rng.normal(size=p)
    f = make_function("linear", p)
    X = rng.normal(size=(7, p))
    phi, _ = exact_shap(f, mu, np.eye(p), X)
    assert np.allclose(phi, f.b * (X - mu), atol=1e-10)


def test_efficiency_and_base_value():
    p = 6
    rng = np.random.default_rng(2)
    S = make_cov(p, 0.6)
    mu = np.zeros(p)
    for name in ["linear", "nonlinear", "interaction"]:
        f = make_function(name, p)
        X = sample_gaussian(rng, 5, mu, S)
        phi, v0 = exact_shap(f, mu, S, X)
        assert np.allclose(phi.sum(1), f(X) - v0, atol=1e-9)
        big = sample_gaussian(rng, 400000, mu, S)
        assert abs(v0[0] - f(big).mean()) < 0.02


def test_analytic_matches_monte_carlo():
    p = 4
    rng = np.random.default_rng(3)
    S = make_cov(p, 0.5)
    mu = np.array([0.3, -0.2, 0.1, 0.0])
    f = make_function("nonlinear", p)
    X = sample_gaussian(rng, 4, mu, S)
    phi_a, _ = exact_shap(f, mu, S, X)
    Z = rng.standard_normal((40000, p))
    phi_mc, _ = exact_shap(f, mu, S, X, mc_Z=Z)
    assert np.max(np.abs(phi_a - phi_mc)) < 0.02


def test_permutation_converges_to_exact():
    p = 6
    rng = np.random.default_rng(4)
    S = make_cov(p, 0.7)
    f = make_function("interaction", p)
    X = sample_gaussian(rng, 3, np.zeros(p), S)
    ex, _ = exact_shap(f, np.zeros(p), S, X)
    pm, _ = permutation_shap(f, np.zeros(p), S, X, 2000, rng)
    assert np.max(np.abs(ex - pm)) < 0.05


def test_em_recovers_moments_under_mcar():
    p = 5
    rng = np.random.default_rng(5)
    S = make_cov(p, 0.5)
    mu = np.arange(p) * 0.5
    X = sample_gaussian(rng, 20000, mu, S)
    X[rng.random(X.shape) < 0.3] = np.nan
    m, C = em_gaussian(X)
    assert np.max(np.abs(m - mu)) < 0.03 and np.max(np.abs(C - S)) < 0.04
