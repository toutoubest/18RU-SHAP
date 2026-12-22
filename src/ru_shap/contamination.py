"""Generate cellwise, clustered, rowwise or mixed contamination.

Returns the contaminated array, a cell mask and a whole-row contamination mask.
Cell replacement and clustered shifts include jitter; rowwise shifts preserve
within-row variation.
"""
import numpy as np


def _sign(rng, size, sign):
    if sign == "positive":
        return np.ones(size)
    if sign == "negative":
        return -np.ones(size)
    return rng.choice([-1.0, 1.0], size=size)


def contaminate(rng, X, mu, sd, eps, kind="cellwise", gamma=4.0, sign="symmetric", jitter=0.5):
    n, p = X.shape
    Xc = X.copy()
    cell = np.zeros((n, p), bool)
    row = np.zeros(n, bool)
    # draw all uniforms up-front so different eps levels are nested (common random numbers)
    U_cell = rng.random((n, p))
    U_row = rng.random(n)
    S_cell = _sign(rng, (n, p), sign)
    S_row = _sign(rng, n, sign)
    Z = rng.standard_normal((n, p))
    start = rng.integers(0, p, n)
    if eps <= 0:
        return Xc, cell, row
    if kind in ("cellwise", "mixed"):
        e = eps if kind == "cellwise" else eps / 2
        m = U_cell < e
        Xc[m] = (mu[None, :] + S_cell * gamma * sd[None, :] + jitter * sd[None, :] * Z)[m]
        cell |= m
    if kind == "clustered":
        k = int(np.ceil(p / 3))
        rows = U_row < min(1.0, eps * p / k)
        for i in np.flatnonzero(rows):
            cols = (start[i] + np.arange(k)) % p
            Xc[i, cols] = mu[cols] + S_row[i] * gamma * sd[cols] + jitter * sd[cols] * Z[i, cols]
            cell[i, cols] = True
    if kind in ("rowwise", "mixed"):
        e = eps if kind == "rowwise" else eps / 2
        rows = U_row < e
        Xc[rows] = X[rows] + S_row[rows, None] * gamma * sd[None, :]
        cell[rows] = True
        row |= rows
    return Xc, cell, row
