import numpy as np
from scipy.stats import chi2, norm
from ru_shap.fc import c_trim, c_taper, kappa_hard, wh_inv, ru_fc_estimate
from ru_shap.two_stage import wilson_hilferty, taper, b_hard
from ru_shap.data_generation import make_cov, sample_gaussian


def test_c_trim_closed_form_matches_mc():
    for k in (1, 3, 6):
        q = norm.ppf(0.75); t = wh_inv(q, k)
        D = chi2.rvs(k, size=2_000_000, random_state=k)
        keep = D <= t
        assert abs(c_trim(k, q) - D[keep].mean() / k) < 2e-3


def test_c_taper_matches_mc():
    a, b = norm.ppf(0.975), norm.ppf(0.99)
    for k in (2, 5):
        D = chi2.rvs(k, size=2_000_000, random_state=10 + k)
        u = taper(wilson_hilferty(D, k), a, b)
        assert abs(c_taper(k, a, b) - np.sum(u * D) / (k * np.sum(u))) < 2e-3


def test_prop3_incomplete_row_weighting_unbiased():
    """E[u{(xt-mu)(xt-mu)'/c_k + C}] = E[u] Sigma for observed subset O, u = taper of WH(d_O^2)."""
    p = 4; S = make_cov(p, 0.6); o = np.array([True, True, False, True]); m = ~o
    X = sample_gaussian(np.random.default_rng(0), 1_000_000, np.zeros(p), S)
    So = S[np.ix_(o, o)]; d2 = np.einsum("ij,jk,ik->i", X[:, o], np.linalg.inv(So), X[:, o])
    a, b = norm.ppf(0.975), norm.ppf(0.99)
    u = taper(wilson_hilferty(d2, 3), a, b)
    B = np.linalg.solve(So, S[np.ix_(o, m)]).T
    xt = X.copy(); xt[:, m] = X[:, o] @ B.T
    C = np.zeros((p, p)); C[np.ix_(m, m)] = S[np.ix_(m, m)] - B @ S[np.ix_(o, m)]
    lhs = (xt * u[:, None]).T @ xt / (c_taper(3, a, b) * u.sum()) + C
    assert np.max(np.abs(lhs - S)) < 6e-3


def test_kappa_hard_closed_form():
    r = np.random.default_rng(1).standard_normal(4_000_000)
    for k in (1, 5):
        b = b_hard(k, 0.01); w = np.abs(r) <= b
        assert abs(np.mean(w * r * r) + np.mean(~w) - kappa_hard(k, 0.01)) < 2e-3


def test_location_symmetry_fc_and_v4a():
    """Proposition 2: reflecting the data reflects the location estimate and leaves the scatter unchanged."""
    from ru_shap.estimators import v4a
    p = 5; S = make_cov(p, 0.5)
    X = sample_gaussian(np.random.default_rng(2), 400, np.zeros(p), S)
    X[np.random.default_rng(3).random(X.shape) < 0.1] = np.nan
    for est in (lambda Z: ru_fc_estimate(Z)[0], lambda Z: v4a(Z)[0]):
        m1, S1 = est(X); m2, S2 = est(-X)
        assert np.allclose(m1, -m2, atol=1e-6) and np.allclose(S1, S2, atol=1e-6)


def test_batched_mc_shap_and_efficiency():
    from ru_shap.conditional_shap import shap_mc
    from ru_shap.nongauss import gauss_mc_value, shapley_from_value
    p = 4; S = make_cov(p, 0.5); mu = np.zeros(p)
    f = lambda X: np.sin(X[:, 0]) + X[:, 1] * X[:, 2] + np.abs(X[:, 3])
    Xe = sample_gaussian(np.random.default_rng(4), 3, mu, S); Z = np.random.default_rng(5).standard_normal((300, p))
    a = shap_mc(f, mu, S, Xe, Z)
    b = shapley_from_value(gauss_mc_value(f, mu, S, Xe, Z), p, 3)
    assert np.allclose(a, b, atol=1e-12)
    v0 = f(mu + Z @ np.linalg.cholesky(S).T).mean()
    assert np.allclose(a.sum(1), f(Xe) - v0, atol=1e-10)      # Shapley efficiency
