import numpy as np


def make_cov(p, rho, dep="ar1", block_size=5):
    if dep == "indep" or rho == 0:
        return np.eye(p)
    if dep == "ar1":
        idx = np.arange(p)
        return rho ** np.abs(idx[:, None] - idx[None, :])
    if dep == "block":
        S = np.eye(p)
        for start in range(0, p, block_size):
            b = slice(start, min(start + block_size, p))
            S[b, b] = rho
        np.fill_diagonal(S, 1.0)
        return S
    raise ValueError(dep)


def sample_gaussian(rng, n, mu, Sigma):
    L = np.linalg.cholesky(Sigma)
    return mu + rng.standard_normal((n, len(mu))) @ L.T
