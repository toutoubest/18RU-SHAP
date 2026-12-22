"""Estimator tuning parameters. V4A in estimators.py overrides the default row taper."""
import numpy as np
from scipy.stats import chi2, norm

# Gaussian EM (classical ML with missing values)
EM_MAX_ITER = 300
EM_TOL = 1e-7

# sklearn MinCovDet support fraction (None = sklearn default h = (n + p + 1) / 2)
MCD_SUPPORT = None

RU_V3 = dict(
    cell_weight="biweight",                         # 'hard' | 'biweight' | 'huber'
    alpha_cell=0.05,                                # per-row family-wise level of the hard cell flags (Stage 1)
    soft_a=float(np.sqrt(chi2.ppf(0.95, 1))),       # 1.96: start of the biweight cell taper
    alpha_soft_end=0.01,                            # taper ends at sqrt(chi2_1(1 - 0.01 / k))
    row_weights=True,
    row_a=float(norm.ppf(0.99)),                    # row taper start (v3; v4a uses Phi^{-1}(0.975))
    row_b=float(norm.ppf(0.999)),                   # row taper end   (v3; v4a uses Phi^{-1}(0.99))
    max_flag_frac=0.5,                              # rows with more than half of their cells removed are discarded
    consistency=True,                               # kappa correction in the E-step and c_row scaling
    start="trimmed",                                # 'trimmed' (Stage 1) | 'pairwise' (robust start only)
    h_frac=0.75,                                    # fraction of rows kept by the Stage-1 concentration steps
    conv_frac=0.0005,
    outer_iter=1,                                   # exactly one reweighting step after Stage 1
    inner_iter=100,
    tol=1e-6,
    ridge=1e-6,
)
