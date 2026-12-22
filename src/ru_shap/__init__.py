"""Robust Gaussian conditional SHAP estimation and attribution sensitivity analysis."""
__version__ = "1.0.0"

from .estimators import V4A, FC_SELECTED, v4a, fc, v3, classical_ml  # noqa: F401
from .conditional_shap import exact_shap, exact_shap_multi, shap_mc  # noqa: F401
from .envelope import bias_envelope, sensitivity_interval, union_envelope, robustness_values, FAMILY  # noqa: F401
from .diagnostic import reliability_contrast, bonferroni_cutoff  # noqa: F401
