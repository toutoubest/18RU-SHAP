"""Simulated attribution-error envelopes and sensitivity intervals.

The envelope is a finite-scenario Monte Carlo maximum, not a guaranteed
bias bound. The resulting sensitivity intervals are not confidence intervals.
"""
import numpy as np

from .contamination import contaminate
from .robust_utils import em_gaussian
from .inference import pack, unpack, shap_vector, cv_bias_aware, robustness_value
from .estimators import v4a


FAMILY = dict(cell=[("cellwise", t, "positive") for t in (2.0, 3.0, 4.0, 6.0)],
              row=[("rowwise", t, "positive") for t in (2.0, 4.0)])


def bias_envelope(theta_hat, p, miss_rate, fs, Xe, est=v4a, eps_list=(0.05, 0.10, 0.20), n_sim=2000, seed=0,
                  family=FAMILY):
    """Compute E0 (clean-sample error), b0 (clean robust-minus-ML contrast)
    and maximum absolute attribution errors over the supplied scenarios.
    One simulated background sample per configuration, with paired draws.
    """
    mu, S = unpack(theta_hat, p)
    rng = np.random.default_rng(seed)
    X = mu + rng.standard_normal((n_sim, p)) @ np.linalg.cholesky(S).T
    M = rng.random(X.shape) < miss_rate
    Xm = X.copy(); Xm[M] = np.nan
    phi_star = shap_vector(theta_hat, fs, Xe, p)
    ph0 = shap_vector(pack(*est(Xm)[0]), fs, Xe, p)
    phc = shap_vector(pack(*em_gaussian(Xm)), fs, Xe, p)
    out = {k: dict(E0=np.abs(ph0[k] - phi_star[k]), b0=ph0[k] - phc[k]) for k in fs}
    sd = np.sqrt(np.diag(S))
    cseed = int(rng.integers(1 << 31))
    for fam, cfgs in family.items():
        for e in eps_list:
            best = {k: out[k]["E0"].copy() for k in fs}
            for kind, t, sign in cfgs:
                Xc, _, _ = contaminate(np.random.default_rng(cseed), X, mu, sd, e, kind, t, sign, 0.5)
                Xc[M] = np.nan
                ph = shap_vector(pack(*est(Xc)[0]), fs, Xe, p)
                for k in fs:
                    best[k] = np.maximum(best[k], np.abs(ph[k] - phi_star[k]))
            for k in fs:
                out[k][f"B_{fam}_{e:.2f}"] = best[k]
    return out


def union_envelope(env, eps_bar, fams=("cell", "row")):
    """Union-family envelope B_cell + B_row - E0 at a computed level eps_bar (heuristic additive combination)."""
    return sum(env[f"B_{f}_{eps_bar:.2f}"] for f in fams) - (len(fams) - 1) * env["E0"]


def sensitivity_interval(phi_hat, se, B, alpha=0.05):
    """SI = phi_hat -/+ cv_alpha(B / se) * se. Returns (lower, upper, half_width)."""
    phi_hat, se, B = (np.asarray(a, float) for a in (phi_hat, se, B))
    h = cv_bias_aware(B / se, alpha) * se
    return phi_hat - h, phi_hat + h, h


def robustness_values(phi_hat, se, B_at_010):
    """Robustness value eps*: largest eps_bar with SI excluding 0, envelope linearised as eps_bar * B(0.10) / 0.10."""
    G = np.asarray(B_at_010, float) / 0.10
    return robustness_value(np.ravel(phi_hat), np.ravel(se), np.ravel(G)).reshape(np.shape(phi_hat))
