"""Check location reflection equivariance and scatter invariance (Proposition 2)."""
import numpy as np
import os
from ru_shap.estimators import v4a, fc
from ru_shap.data_generation import make_cov, sample_gaussian
from ru_shap.missingness import apply_missing
from ru_shap.contamination import contaminate
from ru_shap.experiment_utils import repo_root
rng = np.random.default_rng(424242)
out = []
for trial in range(4):
    p = 5; S0 = make_cov(p, 0.5); c = rng.normal(size=p)
    X = sample_gaussian(rng, 400, np.zeros(p), S0)
    if trial >= 2:
        X, _, _ = contaminate(rng, X, np.zeros(p), np.ones(p), 0.1, "cellwise", 4.0, "positive", 0.5)
    X, _ = apply_missing(rng, X, 0.1)
    for name, est in (("v4a", v4a), ("FC", fc)):
        (m1, S1), (m2, S2) = est(X + c)[0], est(-X + c)[0]
        # reflection about c maps X + c to c - X
        out.append(f"trial {trial} {name}: max|mu(c-X) - (2c - mu(c+X))| = {np.abs(m2 - (2 * c - m1)).max():.2e}, "
                   f"max|Sigma diff| = {np.abs(S2 - S1).max():.2e}")
print("\n".join(out))
res = os.path.join(repo_root(os.path.dirname(os.path.abspath(__file__))), "results"); os.makedirs(res, exist_ok=True)
open(os.path.join(res, "equivariance_check.txt"), "w").write("\n".join(out) + "\n")
