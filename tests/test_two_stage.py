import shutil
import numpy as np
import pytest
from scipy.stats import chi2

from ru_shap.data_generation import make_cov, sample_gaussian
from ru_shap.contamination import contaminate
from ru_shap.missingness import apply_missing
from ru_shap.two_stage import (ru_v3_estimate, weighted_em, V3Config, wilson_hilferty, _loo, _cond,
                        reliability_row, b_hard)


def _trimmed_loglik(X, obs, W, u, mu, S):
    ll = 0.0
    for i in range(X.shape[0]):
        t = np.flatnonzero(obs[i] & (W[i] > 0.5))
        if u[i] == 0 or t.size == 0:
            continue
        d = X[i, t] - mu[t]
        St = S[np.ix_(t, t)]
        ll += -0.5 * (np.linalg.slogdet(2 * np.pi * St)[1] + d @ np.linalg.solve(St, d))
    return ll


def test_hard_weighted_em_is_monotone_ascent_of_trimmed_likelihood():
    rng = np.random.default_rng(0)
    p = 5
    X = sample_gaussian(rng, 300, np.zeros(p), make_cov(p, 0.6))
    X[rng.random(X.shape) < 0.2] = np.nan
    obs = ~np.isnan(X)
    W = (rng.random(X.shape) > 0.05).astype(float)
    u = (rng.random(300) > 0.1).astype(float)
    mu, S = np.ones(p), 2 * np.eye(p)
    Xz = np.where(obs, X, 0.0)
    prev = _trimmed_loglik(Xz, obs, W, u, mu, S)
    for _ in range(15):
        mu, S, _, _ = weighted_em(X, obs, W, u, mu, S, max_iter=1, tol=0)
        cur = _trimmed_loglik(Xz, obs, W, u, mu, S)
        assert cur >= prev - 1e-8
        prev = cur


def test_standardized_residuals_are_N01_under_missingness():
    """calibration claim: r_ij ~ N(0,1) for any observed pattern when (mu, Sigma) are the truth."""
    rng = np.random.default_rng(1)
    p = 6
    S = make_cov(p, 0.7)
    X = sample_gaussian(rng, 20000, np.zeros(p), S)
    rs = {2: [], 6: []}
    for i in range(4000):
        for k in rs:
            t = np.sort(rng.choice(p, k, replace=False))
            r, _, _ = _loo(X[i, t], np.zeros(k), S[np.ix_(t, t)])
            rs[k].append(r[0])
    for k, r in rs.items():
        r = np.array(r)
        assert abs(r.mean()) < 0.05 and abs(r.var() - 1) < 0.07, (k, r.var())


def test_mahalanobis_decomposition_used_by_greedy_step():
    rng = np.random.default_rng(2)
    p = 5
    S = make_cov(p, 0.5)
    x = rng.normal(size=p) * 2
    r, _, d2 = _loo(x, np.zeros(p), S)
    for j in range(p):
        T = np.ones(p, bool); T[j] = False
        t = np.flatnonzero(T)
        _, _, d2_minus = _loo(x[t], np.zeros(p - 1), S[np.ix_(t, t)])
        assert np.isclose(d2, d2_minus + r[j] ** 2)


def test_wilson_hilferty_upper_tail_calibrated_for_all_dimensions():
    """Only the upper tail is used (row taper at z>2.33, rejection at z>3.09)."""
    from scipy.stats import norm
    for k in [1, 2, 3, 10]:
        z = wilson_hilferty(chi2.rvs(k, size=400000, random_state=k), k)
        assert abs((z > norm.ppf(0.99)).mean() - 0.01) < 0.0015
        assert abs((z > norm.ppf(0.999)).mean() - 0.001) < 0.0003


def test_kappa_matches_monte_carlo():
    cfg = V3Config()
    r = np.random.default_rng(3).standard_normal(2_000_000)
    for k in [1, 8]:
        w = cfg.cell_w(r, k)
        assert abs(np.mean(w * r * r) + np.mean(1 - w) - cfg.kappa(k)) < 3e-3


def test_v3_scatter_bias_small_on_clean_data_with_missingness():
    """Mean variance bias over seeds within 2.5% (EM-level accuracy is checked separately)."""
    p = 6
    S = make_cov(p, 0.5)
    diag_bias, off_bias = [], []
    for seed in range(3):
        rng = np.random.default_rng(40 + seed)
        X = sample_gaussian(rng, 6000, np.zeros(p), S)
        X, _ = apply_missing(rng, X, 0.2)
        (mu, Sh), = ru_v3_estimate(X)
        assert np.max(np.abs(mu)) < 0.06
        diag_bias.append(np.mean(np.diag(Sh - S)))
        off_bias.append(np.mean((Sh - S)[np.triu_indices(p, 1)]))
    assert abs(np.mean(diag_bias)) < 0.025, diag_bias
    assert abs(np.mean(off_bias)) < 0.025, off_bias


def test_v3_detects_rows_and_cells():
    p = 8
    S = make_cov(p, 0.5)
    X = sample_gaussian(np.random.default_rng(5), 600, np.zeros(p), S)
    for kind in ["rowwise", "cellwise", "mixed"]:
        Xc, cm, rm = contaminate(np.random.default_rng(6), X, np.zeros(p), np.ones(p), 0.1, kind, 6.0)
        comps, info = ru_v3_estimate(Xc, return_info=True)
        assert info["cell_flags"][cm].mean() > 0.9, kind
        assert info["cell_flags"][~cm].mean() < 0.02, kind
        if rm.any():
            assert info["row_flags"][rm].mean() > 0.9
        assert np.linalg.eigvalsh(comps[0][1]).min() > 0


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript not available")
def test_r_bridge_roundtrip():
    from ru_shap.r_bridge import run_r_batch
    p = 4
    X = sample_gaussian(np.random.default_rng(7), 200, np.zeros(p), make_cov(p, 0.5))
    X[0, 0] = np.nan
    res = run_r_batch({"t": X})["t"]
    for m, r in res.items():
        assert r["ok"], m
        assert np.max(np.abs(r["Sigma"] - make_cov(p, 0.5))) < 0.35, m




def test_linear_shap_invariant_to_covariance_scale_but_nonlinear_is_not():
    """Proposition 5(c): linear-f conditional SHAP is invariant to Sigma -> c Sigma; nonlinear f is not."""
    from ru_shap.functions import make_function
    from ru_shap.conditional_shap import exact_shap
    p = 5
    S = make_cov(p, 0.6)
    X = sample_gaussian(np.random.default_rng(9), 4, np.zeros(p), S)
    lin, nl = make_function("linear", p), make_function("nonlinear", p)
    a, _ = exact_shap(lin, np.zeros(p), S, X)
    b, _ = exact_shap(lin, np.zeros(p), 1.7 * S, X)
    assert np.allclose(a, b)
    c, _ = exact_shap(nl, np.zeros(p), S, X)
    d, _ = exact_shap(nl, np.zeros(p), 1.7 * S, X)
    assert not np.allclose(c, d)
