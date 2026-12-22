"""Shared estimation building blocks: Gaussian EM with missing values, Qn scale,
pairwise rank correlation, nearest-PD projection."""
import numpy as np
from scipy.stats import rankdata

from . import config


def nearest_pd_corr(R, eps=1e-4):
    R = (R + R.T) / 2
    w, V = np.linalg.eigh(R)
    w = np.maximum(w, eps * max(w.max(), 1e-8))
    R2 = (V * w) @ V.T
    d = np.sqrt(np.diag(R2))
    return R2 / np.outer(d, d)


def qn_scale(x):
    """Rousseeuw-Croux Qn (consistency constant 2.2219, finite-sample factor ignored for n>=100)."""
    x = x[~np.isnan(x)]
    n = x.size
    if n < 2:
        return np.nan
    i, j = np.triu_indices(n, 1)
    d = np.abs(x[i] - x[j])
    h = n // 2 + 1
    k = h * (h - 1) // 2
    return 2.2219 * np.partition(d, k - 1)[k - 1]


def mad_scale(x):
    x = x[~np.isnan(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def pairwise_spearman_corr(X):
    """Pairwise-complete Spearman correlation mapped to Pearson scale via 2 sin(pi r / 6)."""
    p = X.shape[1]
    R = np.eye(p)
    obs = ~np.isnan(X)
    for a in range(p):
        for b in range(a + 1, p):
            ok = obs[:, a] & obs[:, b]
            if ok.sum() < 5:
                r = 0.0
            else:
                r = np.corrcoef(rankdata(X[ok, a]), rankdata(X[ok, b]))[0, 1]
            R[a, b] = R[b, a] = 2 * np.sin(np.pi * r / 6)
    return R


def em_gaussian(X, mu0=None, Sigma0=None, max_iter=None, tol=None):
    """ML estimate of (mu, Sigma) for N(mu, Sigma) data with NaNs (ignorable missingness)."""
    max_iter = max_iter or config.EM_MAX_ITER
    tol = tol or config.EM_TOL
    M = np.isnan(X)
    keep = ~M.all(1)
    X, M = X[keep], M[keep]
    n, p = X.shape
    pats, inv = np.unique(M, axis=0, return_inverse=True)
    inv = inv.ravel()
    groups = [np.flatnonzero(inv == g) for g in range(len(pats))]
    if mu0 is None:
        mu = np.nanmean(X, 0)
        Sigma = np.diag(np.nanvar(X, 0) + 1e-6)
    else:
        mu, Sigma = mu0.copy(), Sigma0.copy()
    X0 = np.where(M, 0.0, X)
    for it in range(max_iter):
        sx = np.zeros(p)
        sxx = np.zeros((p, p))
        for pat, rows in zip(pats, groups):
            Xg = X0[rows].copy()
            if not pat.any():
                sx += Xg.sum(0)
                sxx += Xg.T @ Xg
                continue
            m, o = pat, ~pat
            B = np.linalg.solve(Sigma[np.ix_(o, o)], Sigma[np.ix_(o, m)]).T
            Xg[:, m] = mu[m] + (Xg[:, o] - mu[o]) @ B.T
            Cmm = Sigma[np.ix_(m, m)] - B @ Sigma[np.ix_(o, m)]
            sx += Xg.sum(0)
            sxx += Xg.T @ Xg
            sxx[np.ix_(m, m)] += len(rows) * Cmm
        mu_new = sx / n
        Sig_new = sxx / n - np.outer(mu_new, mu_new)
        Sig_new = (Sig_new + Sig_new.T) / 2
        delta = np.max(np.abs(mu_new - mu)) + np.max(np.abs(Sig_new - Sigma))
        mu, Sigma = mu_new, Sig_new
        if delta < tol:
            break
    return mu, Sigma


def robust_start(X):
    """Robust starting values: coordinatewise medians, Qn scales and the PD-projected pairwise Spearman correlation."""
    p = X.shape[1]
    med = np.nanmedian(X, 0)
    s = np.array([qn_scale(X[:, j]) for j in range(p)])
    R = nearest_pd_corr(pairwise_spearman_corr(X))
    return med, R * np.outer(s, s)
