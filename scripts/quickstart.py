"""Example of conditional SHAP estimation with incomplete and contaminated Gaussian data.

Includes sensitivity intervals (not confidence intervals) and the reliability diagnostic.
"""
import numpy as np

from ru_shap import v4a, V4A, exact_shap_multi, bias_envelope, union_envelope, sensitivity_interval, robustness_values
from ru_shap import reliability_contrast, bonferroni_cutoff
from ru_shap.functions import make_function
from ru_shap.simulation import gen
from ru_shap.inference import FrozenFit, twostep_cov, sandwich_cov, joint_cov_twostep, jacobian, shap_vector

p, n = 5, 500
X, Xe, mu0, S0, *_ = gen(dict(p=p, n=n, eps=0.10, kind="cellwise", gamma=4.0, sign="positive", n_eval=3), rep=0, seed=2026)
f = {"nonlinear": make_function("nonlinear", p)}
truth = exact_shap_multi(f, mu0, S0, Xe)["nonlinear"].ravel()

fit_rob = FrozenFit(X, "v3", cfg_overrides=V4A)          # RU-SHAP v4a in estimating-equation form
fit_ml = FrozenFit(X, "classical")
phi_rob = shap_vector(fit_rob.theta, f, Xe, p)["nonlinear"]
phi_ml = shap_vector(fit_ml.theta, f, Xe, p)["nonlinear"]
print(f"attribution RMSE vs clean truth: classical ML {np.sqrt(np.mean((phi_ml - truth) ** 2)):.3f}, "
      f"RU-SHAP v4a {np.sqrt(np.mean((phi_rob - truth) ** 2)):.3f}")

J_rob, J_ml = jacobian(fit_rob.theta, f, Xe, p)["nonlinear"], jacobian(fit_ml.theta, f, Xe, p)["nonlinear"]
V_rob, V_joint = twostep_cov(fit_rob), joint_cov_twostep(fit_ml, fit_rob)
se = np.sqrt(np.einsum("ad,de,ae->a", J_rob, V_rob, J_rob))
L = np.hstack([J_ml, -J_rob])
se_diff = np.sqrt(np.maximum(np.einsum("ad,de,ae->a", L, V_joint, L), 1e-16))

env = bias_envelope(fit_rob.theta, p, 1 - fit_rob.obs.mean(), f, Xe, est=v4a, eps_list=(0.10,), n_sim=2000, seed=1)["nonlinear"]
B = union_envelope(env, 0.10)
lo, hi, _ = sensitivity_interval(phi_rob, se, B)
eps_star = robustness_values(phi_rob, se, B)
D_c = reliability_contrast(phi_ml, phi_rob, env["b0"], se_diff, n, n_sim=2000)

print(f"\n{'point':>5} {'feat':>4} {'truth':>7} {'ML':>7} {'v4a':>7} {'SE':>6} {'SI(0.10) lower':>15} {'upper':>7} {'eps*':>5} {'D_c':>6}")
for a in range(len(truth)):
    print(f"{a // p:>5} {a % p:>4} {truth[a]:7.3f} {phi_ml[a]:7.3f} {phi_rob[a]:7.3f} {se[a]:6.3f} {lo[a]:15.3f} {hi[a]:7.3f} "
          f"{eps_star[a]:5.2f} {D_c[a]:6.2f}")
print(f"\nSI(0.10) covers the clean truth for {np.mean((lo <= truth) & (truth <= hi)):.0%} of the attributions; "
      f"{np.mean(np.abs(D_c) > bonferroni_cutoff(p)):.0%} of the classical attributions are flagged by D_c.")
