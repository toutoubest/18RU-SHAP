"""MCAR / MAR missingness. Applied after contamination (so outlying cells can also go missing)."""
import numpy as np
from scipy.optimize import brentq


def mcar(rng, X, rate):
    M = rng.random(X.shape) < rate
    Xm = X.copy()
    Xm[M] = np.nan
    return Xm, M


def mar(rng, X, rate, driver=0, slope=1.5):
    """Column `driver` always observed; other columns missing with prob logistic(a + slope*z_driver),
    a calibrated so that the overall missing rate equals `rate`."""
    n, p = X.shape
    Xm = X.copy()
    M = np.zeros((n, p), bool)
    if rate <= 0:
        return Xm, M
    z = X[:, driver]
    z = (z - np.median(z)) / (1.4826 * np.median(np.abs(z - np.median(z))))
    target = rate * p / (p - 1)
    f = lambda a: np.mean(1 / (1 + np.exp(-(a + slope * z)))) - target
    a = brentq(f, -20, 20)
    prob = 1 / (1 + np.exp(-(a + slope * z)))
    for j in range(p):
        if j == driver:
            continue
        M[:, j] = rng.random(n) < prob
    Xm[M] = np.nan
    return Xm, M


def apply_missing(rng, X, rate, mech="mcar"):
    if rate <= 0:
        return X.copy(), np.zeros_like(X, dtype=bool)
    return mcar(rng, X, rate) if mech == "mcar" else mar(rng, X, rate)
