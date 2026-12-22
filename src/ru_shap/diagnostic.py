"""Contrast classical and robust conditional SHAP estimates.

A small contrast does not establish attribution accuracy.
"""
import numpy as np
from scipy.stats import norm


def reliability_contrast(phi_classical, phi_robust, b0, se_diff, n, n_sim=2000):
    """Centered robust-versus-ML contrast with a shared-data standard error and Monte Carlo adjustment."""
    return (np.asarray(phi_classical) - np.asarray(phi_robust) + np.asarray(b0)) / (
        np.asarray(se_diff) * np.sqrt(1.0 + n / n_sim))


def bonferroni_cutoff(p, level=0.05):
    """Two-sided Bonferroni cutoff over p features: z_{1 - level / (2p)}."""
    return float(norm.ppf(1 - level / (2 * p)))


def flag(D_c, p, level=0.05):
    return np.abs(D_c) > bonferroni_cutoff(p, level)
