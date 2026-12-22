"""Sensitivity-interval and diagnostic helpers."""
import numpy as np
from scipy.stats import norm

from ru_shap.inference import cv_bias_aware, robustness_value
from ru_shap.envelope import sensitivity_interval, union_envelope
from ru_shap.diagnostic import reliability_contrast, bonferroni_cutoff


def test_cv_bias_aware_lemma_2():
    t = np.linspace(0, 8, 41)
    c = cv_bias_aware(t)
    cover = norm.cdf(c - t) - norm.cdf(-c - t)
    assert np.allclose(cover, 0.95, atol=1e-6)
    assert np.all(c <= norm.ppf(0.975) + t + 1e-12)
    assert abs(c[0] - norm.ppf(0.975)) < 1e-6


def test_sensitivity_interval_and_union_envelope():
    env = {"E0": np.array([0.01]), "B_cell_0.10": np.array([0.05]), "B_row_0.10": np.array([0.03])}
    B = union_envelope(env, 0.10)
    assert np.allclose(B, 0.07)
    lo, hi, h = sensitivity_interval([1.0], [0.1], B)
    assert np.allclose(hi - lo, 2 * h) and h[0] > norm.ppf(0.975) * 0.1


def test_robustness_value_monotone_in_signal():
    eps = robustness_value(np.array([0.3, 0.6, 1.2]), np.array([0.1, 0.1, 0.1]), np.array([1.0, 1.0, 1.0]))
    assert eps[0] <= eps[1] <= eps[2]


def test_reliability_contrast_and_cutoff():
    D = reliability_contrast(1.0, 0.8, -0.1, 0.05, n=2000, n_sim=2000)
    assert np.isclose(D, 0.1 / (0.05 * np.sqrt(2)))
    assert np.isclose(bonferroni_cutoff(5), norm.ppf(1 - 0.005))
