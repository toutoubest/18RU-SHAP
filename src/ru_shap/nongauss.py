"""Conditional value functions for multivariate t data and fitted prediction models."""
from math import factorial
import numpy as np

from .conditional_shap import coalition_moments


def shapley_from_value(value, p, n_eval):
    masks = np.arange(2 ** p)
    bits = (masks[:, None] >> np.arange(p)) & 1
    V = np.empty((2 ** p, n_eval))
    for mk in masks:
        V[mk] = value(np.flatnonzero(bits[mk]))
    w = np.array([factorial(s) * factorial(p - s - 1) / factorial(p) for s in range(p)])
    sizes = bits.sum(1)
    phi = np.zeros((n_eval, p))
    for j in range(p):
        idx = masks[bits[:, j] == 0]
        phi[:, j] = (w[sizes[idx]][:, None] * (V[idx | (1 << j)] - V[idx])).sum(0)
    return phi


def gauss_mc_value(f, mu, S, Xe, Zstd):
    """E[f(X) | X_S = x_S] under N(mu, S) by MC with common standard normals Zstd (K, p)."""
    def value(Sx):
        m, C = coalition_moments(mu, S, Sx, Xe)
        U = np.setdiff1d(np.arange(len(mu)), Sx)
        if U.size == 0:
            return f(Xe)
        L = np.linalg.cholesky(C[np.ix_(U, U)] + 1e-10 * np.eye(U.size))
        K = Zstd.shape[0]
        Xs = np.repeat(m[:, None, :], K, axis=1)
        Xs[:, :, U] += Zstd[:, U] @ L.T
        return f(Xs.reshape(-1, len(mu))).reshape(Xe.shape[0], K).mean(1)
    return value


def t_oracle_value(f, mu, Sig, nu, Xe):
    p = len(mu)

    def value(Sx):
        out = np.empty(Xe.shape[0])
        if Sx.size == 0:
            return f.expect(np.tile(mu, (Xe.shape[0], 1)), nu / (nu - 2) * Sig)
        m, C = coalition_moments(mu, Sig, Sx, Xe)
        Kinv = np.linalg.inv(Sig[np.ix_(Sx, Sx)])
        for i in range(Xe.shape[0]):
            d = Xe[i, Sx] - mu[Sx]
            d2 = d @ Kinv @ d
            out[i] = f.expect(m[i:i + 1], (nu + d2) / (nu + Sx.size - 2) * C)[0]
        return out
    return value


def m_true(X):
    return 2 * X[:, 0] + np.sin(2 * X[:, 1]) + X[:, 2] ** 2 / 2 + X[:, 0] * X[:, 3] - X[:, 4] * 0.5
