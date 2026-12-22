"""Estimator entry points.

v4a: RU-SHAP; fc: RU-SHAP-C; v3: alternative row weighting.
Each returns a list containing (mu, Sigma). Keyword arguments override tuning parameters.
"""
from scipy.stats import norm

from .two_stage import ru_v3_estimate
from .fc import ru_fc_estimate
from .robust_utils import em_gaussian
from .baselines import mcd, pairwise_cellwise

V4A = dict(row_a=float(norm.ppf(0.975)), row_b=float(norm.ppf(0.99)))
FC_SELECTED = dict(alpha1=0.05, alpha2=0.01)


def v4a(X, **kw):
    return ru_v3_estimate(X, **{**V4A, **kw})


def fc(X, **kw):
    return ru_fc_estimate(X, **{**FC_SELECTED, **kw})


def v3(X, **kw):
    return ru_v3_estimate(X, **kw)


def classical_ml(X):
    return [em_gaussian(X)]


def pairwise_spearman(X):
    return pairwise_cellwise(X)


__all__ = ["V4A", "FC_SELECTED", "v4a", "fc", "v3", "classical_ml", "mcd", "pairwise_spearman"]
