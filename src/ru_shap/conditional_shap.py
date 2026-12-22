"""Gaussian conditional SHAP.

Exact enumeration or permutation sampling of coalitions; conditional expectations
are evaluated analytically or by Monte Carlo using common random numbers.
"""
from math import factorial
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def coalition_moments(mu, Sigma, S, Xeval):
    """Conditional mean (n_eval, p) and conditional covariance (p, p) given X_S = x_S."""
    p = len(mu)
    S = np.asarray(S, int)
    if S.size == 0:
        return np.tile(mu, (Xeval.shape[0], 1)), Sigma.copy()
    if S.size == p:
        return Xeval.copy(), np.zeros((p, p))
    Sss = Sigma[np.ix_(S, S)]
    c = cho_factor(Sss + 1e-12 * np.trace(Sss) / S.size * np.eye(S.size))
    K = cho_solve(c, Sigma[S, :]).T                     # p x |S| = Sigma[:,S] Sss^-1
    m = mu + (Xeval[:, S] - mu[S]) @ K.T
    C = Sigma - K @ Sigma[S, :]
    m[:, S] = Xeval[:, S]
    C[S, :] = 0.0
    C[:, S] = 0.0
    C = (C + C.T) / 2
    return m, C


def _value(f, mu, Sigma, S, Xeval, mc_Z=None):
    m, C = coalition_moments(mu, Sigma, S, Xeval)
    if mc_Z is None:
        return f.expect(m, C)
    # Monte Carlo with common random numbers: X = m + Z L'
    U = np.setdiff1d(np.arange(len(mu)), S)
    if U.size == 0:
        return f(Xeval)
    L = np.linalg.cholesky(C[np.ix_(U, U)] + 1e-12 * np.eye(U.size))
    K = mc_Z.shape[0]
    Xs = np.repeat(m[:, None, :], K, axis=1)
    Xs[:, :, U] += mc_Z[:, U] @ L.T
    return f(Xs).mean(axis=1)


def _popcount(a):
    return np.array([bin(int(x)).count("1") for x in a])


def shapley_weights(p):
    return np.array([factorial(s) * factorial(p - s - 1) / factorial(p) for s in range(p)])


def exact_shap(f, mu, Sigma, Xeval, mc_Z=None):
    """Exact enumeration of all 2^p coalitions. Returns phi (n_eval, p) and v(empty)."""
    p = len(mu)
    masks = np.arange(2 ** p)
    bits = (masks[:, None] >> np.arange(p)) & 1
    V = np.empty((2 ** p, Xeval.shape[0]))
    for mk in masks:
        V[mk] = _value(f, mu, Sigma, np.flatnonzero(bits[mk]), Xeval, mc_Z)
    w = shapley_weights(p)
    sizes = bits.sum(1)
    phi = np.zeros((Xeval.shape[0], p))
    for j in range(p):
        idx = masks[bits[:, j] == 0]
        phi[:, j] = (w[sizes[idx]][:, None] * (V[idx | (1 << j)] - V[idx])).sum(0)
    return phi, V[0]


def exact_shap_multi(fs, mu, Sigma, Xeval):
    """Exact analytic SHAP for several functions sharing the coalition moments (cached)."""
    p = len(mu)
    masks = np.arange(2 ** p)
    bits = (masks[:, None] >> np.arange(p)) & 1
    V = {k: np.empty((2 ** p, Xeval.shape[0])) for k in fs}
    for mk in masks:
        m, C = coalition_moments(mu, Sigma, np.flatnonzero(bits[mk]), Xeval)
        for k, f in fs.items():
            V[k][mk] = f.expect(m, C)
    w = shapley_weights(p)
    sizes = bits.sum(1)
    out = {}
    for k in fs:
        phi = np.zeros((Xeval.shape[0], p))
        for j in range(p):
            idx = masks[bits[:, j] == 0]
            phi[:, j] = (w[sizes[idx]][:, None] * (V[k][idx | (1 << j)] - V[k][idx])).sum(0)
        out[k] = phi
    return out


def permutation_shap(f, mu, Sigma, Xeval, n_perm, rng, mc_Z=None):
    """Antithetic permutation sampling with coalition cache (for moderate p)."""
    p = len(mu)
    cache = {}

    def val(mask):
        if mask not in cache:
            S = [j for j in range(p) if (mask >> j) & 1]
            cache[mask] = _value(f, mu, Sigma, S, Xeval, mc_Z)
        return cache[mask]

    phi = np.zeros((Xeval.shape[0], p))
    perms = []
    for _ in range(n_perm // 2):
        pi = rng.permutation(p)
        perms += [pi, pi[::-1]]
    for pi in perms:
        mask, prev = 0, val(0)
        for j in pi:
            mask |= 1 << int(j)
            cur = val(mask)
            phi[:, j] += cur - prev
            prev = cur
    return phi / len(perms), val(0)


def gaussian_conditional_shap(f, mu, Sigma, Xeval, method="auto", n_perm=200, rng=None, mc_Z=None):
    p = len(mu)
    if method == "auto":
        method = "exact" if p <= 12 else "permutation"
    if method == "exact":
        return exact_shap(f, mu, Sigma, Xeval, mc_Z)
    rng = rng or np.random.default_rng(0)
    return permutation_shap(f, mu, Sigma, Xeval, n_perm, rng, mc_Z)


def oracle_shap(f, mu0, Sigma0, Xeval, **kw):
    """Ground truth: clean-population conditional SHAP (analytic value function)."""
    return gaussian_conditional_shap(f, mu0, Sigma0, Xeval, **kw)


def shap_mc(f, mu, S, Xe, Z):
    """Batched MC conditional SHAP: all 2^p coalitions evaluated in one call of f (common random numbers Z)."""
    from math import factorial
    p, ne, K = len(mu), Xe.shape[0], Z.shape[0]
    masks = np.arange(2 ** p)
    bits = (masks[:, None] >> np.arange(p)) & 1
    blocks = []
    for mk in masks:
        Sx = np.flatnonzero(bits[mk])
        m, C = coalition_moments(mu, S, Sx, Xe)
        U = np.setdiff1d(np.arange(p), Sx)
        Xs = np.repeat(m[:, None, :], K, axis=1)
        if U.size:
            CU = C[np.ix_(U, U)]
            try:
                L = np.linalg.cholesky(CU + 1e-10 * np.eye(U.size))
            except np.linalg.LinAlgError:                   # numerically non-PD conditional covariance
                w_, V_ = np.linalg.eigh((CU + CU.T) / 2)
                L = V_ * np.sqrt(np.clip(w_, 1e-10, None))
            Xs[:, :, U] += Z[:, U] @ L.T
        blocks.append(Xs.reshape(-1, p))
    V = f(np.vstack(blocks)).reshape(2 ** p, ne, K).mean(2)
    w = np.array([factorial(s) * factorial(p - s - 1) / factorial(p) for s in range(p)])
    sizes = bits.sum(1)
    phi = np.zeros((ne, p))
    for j in range(p):
        idx = masks[bits[:, j] == 0]
        phi[:, j] = (w[sizes[idx]][:, None] * (V[idx | (1 << j)] - V[idx])).sum(0)
    return phi
