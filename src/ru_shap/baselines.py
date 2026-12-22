"""Python baseline estimators. Each returns a list containing (mu, Sigma)."""
import numpy as np
from sklearn.covariance import MinCovDet

from . import config
from .robust_utils import em_gaussian, qn_scale, pairwise_spearman_corr, nearest_pd_corr


def classical_em(X, seed=0):
    """Classical ML (EM) fit treating all observed cells as clean."""
    return [em_gaussian(X)]


def mcd(X, seed=0):
    """Rowwise-robust MCD (reweighted, consistency-corrected) on median-imputed data."""
    Xi = np.where(np.isnan(X), np.nanmedian(X, 0), X)
    est = MinCovDet(random_state=seed, support_fraction=config.MCD_SUPPORT).fit(Xi)
    return [(est.location_, est.covariance_)]


def pairwise_cellwise(X, seed=0):
    """Pairwise cellwise-robust estimator: medians and Qn scales, pairwise-complete Spearman correlations mapped to the
    Pearson scale by 2 sin(pi r / 6), and a nearest positive-definite projection."""
    p = X.shape[1]
    med = np.nanmedian(X, 0)
    s = np.array([qn_scale(X[:, j]) for j in range(p)])
    R = nearest_pd_corr(pairwise_spearman_corr(X))
    return [(med, R * np.outer(s, s))]
