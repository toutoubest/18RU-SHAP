"""Attribution Jacobians, sandwich covariance estimates and bias-aware critical values.

The two-step sandwich propagates Stage-1 estimation error through Stage-2
weights but omits the uncertainty of Stage-1 row and cell selection.
Joint covariance estimates use stacked scores from the same observations.
See Newey and McFadden (1994) and Armstrong and Kolesar (2021).
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

from .conditional_shap import exact_shap_multi
from .two_stage import V3Config, ru_v3_estimate


# parameterisation
def vech_idx(p):
    return np.tril_indices(p)


def pack(mu, S):
    return np.concatenate([mu, S[vech_idx(len(mu))]])


def unpack(theta, p):
    mu = theta[:p].copy()
    S = np.zeros((p, p))
    S[vech_idx(p)] = theta[p:]
    S = S + S.T - np.diag(np.diag(S))
    return mu, S


def shap_vector(theta, fs, Xeval, p):
    mu, S = unpack(theta, p)
    ph = exact_shap_multi(fs, mu, S, Xeval)
    return {k: v.ravel() for k, v in ph.items()}           # (n_eval*p,) per function


def jacobian(theta, fs, Xeval, p, rel=1e-5):
    d = theta.size
    J = {k: np.zeros((Xeval.shape[0] * p, d)) for k in fs}
    for a in range(d):
        h = rel * max(1.0, abs(theta[a]))
        tp, tm = theta.copy(), theta.copy()
        tp[a] += h
        tm[a] -= h
        fp, fm = shap_vector(tp, fs, Xeval, p), shap_vector(tm, fs, Xeval, p)
        for k in fs:
            J[k][:, a] = (fp[k] - fm[k]) / (2 * h)
    return J


def jacobian_linear(b, mu, S, Xeval):
    """Analytic attribution Jacobian for linear prediction functions."""
    from math import factorial
    p = len(mu)
    vi = vech_idx(p)
    ne = Xeval.shape[0]
    masks = np.arange(2 ** p)
    bits = (masks[:, None] >> np.arange(p)) & 1
    dV = np.zeros((2 ** p, ne, p + len(vi[0])))
    for mk in masks:
        Sx = np.flatnonzero(bits[mk])
        if Sx.size == 0:
            dV[mk, :, :p] = b
            continue
        if Sx.size == p:
            continue
        Sss_inv = np.linalg.inv(S[np.ix_(Sx, Sx)])
        BS = S[:, Sx] @ Sss_inv                      # p x s
        E = np.zeros((Sx.size, p)); E[np.arange(Sx.size), Sx] = 1
        dmu = (np.eye(p) - BS @ E).T @ b             # d v / d mu
        dV[mk, :, :p] = dmu
        r = (Xeval[:, Sx] - mu[Sx]) @ Sss_inv.T      # ne x s : Sss^-1 (x_S - mu_S)
        bB = b @ BS                                  # s
        for c, (i, j) in enumerate(zip(*vi)):
            # dSigma = E_ij + E_ji (i != j) or E_ii
            dS = np.zeros((p, p)); dS[i, j] = 1; dS[j, i] = 1
            g = b @ dS[:, Sx] - bB @ dS[np.ix_(Sx, Sx)]   # s
            dV[mk, :, p + c] = r @ g
    w = np.array([factorial(s) * factorial(p - s - 1) / factorial(p) for s in range(p)])
    sizes = bits.sum(1)
    J = np.zeros((ne, p, dV.shape[2]))
    for j in range(p):
        idx = masks[bits[:, j] == 0]
        J[:, j, :] = (w[sizes[idx]][:, None, None] * (dV[idx | (1 << j)] - dV[idx])).sum(0)
    return J.reshape(ne * p, -1)


# estimating functions
def psi_rows(X, obs, W, u, delta, theta, p):
    """Per-row estimating functions (n, d) of the weighted EM fixed point with (W, u, delta) held fixed."""
    mu, S = unpack(theta, p)
    n = X.shape[0]
    vi = vech_idx(p)
    Xz = np.where(obs, X, 0.0)
    trusted = (W >= 1 - 1e-12) & obs
    out = np.zeros((n, p + len(vi[0])))
    keep = u > 0
    pats, inv = np.unique(trusted[keep], axis=0, return_inverse=True)
    inv = inv.ravel()
    kidx = np.flatnonzero(keep)
    for g, pat in enumerate(pats):
        rows = kidx[inv == g]
        o, m = pat, ~pat
        Xg = Xz[rows].copy()
        if o.any() and m.any():
            Binv = np.linalg.solve(S[np.ix_(o, o)], S[np.ix_(o, m)]).T
            mm = mu[m] + (Xg[:, o] - mu[o]) @ Binv.T
            Cmm = S[np.ix_(m, m)] - Binv @ S[np.ix_(o, m)]
        elif m.any():
            mm = np.tile(mu[m], (len(rows), 1)); Cmm = S[np.ix_(m, m)]
        else:
            mm = np.zeros((len(rows), 0)); Cmm = np.zeros((0, 0))
        wm = np.where(obs[np.ix_(rows, np.flatnonzero(m))], W[np.ix_(rows, np.flatnonzero(m))], 0.0)
        xm_obs = Xg[:, m]
        xt = Xg.copy()
        xt[:, m] = wm * xm_obs + (1 - wm) * mm
        A = np.einsum("ri,rj->rij", xt, xt)
        if m.any():
            mi = np.flatnonzero(m)
            Ct = np.einsum("ri,rj->rij", 1 - wm, 1 - wm) * Cmm[None]
            dg = (1 - wm) * np.diag(Cmm)[None] + wm * (1 - wm) * (xm_obs - mm) ** 2
            Ct[:, np.arange(len(mi)), np.arange(len(mi))] = dg
            A[np.ix_(np.arange(len(rows)), mi, mi)] += Ct
        A[:, np.arange(p), np.arange(p)] += np.where(obs[rows], delta[rows], 0.0)
        R = A - np.outer(mu, mu)[None] - S[None]
        out[rows, :p] = u[rows, None] * (xt - mu)
        out[rows, p:] = u[rows, None] * R[:, vi[0], vi[1]]
    return out


def jac_psibar(X, obs, W, u, delta, theta, p, rel=1e-5):
    d = theta.size
    A = np.zeros((d, d))
    for a in range(d):
        h = rel * max(1.0, abs(theta[a]))
        tp, tm = theta.copy(), theta.copy()
        tp[a] += h; tm[a] -= h
        A[:, a] = -(psi_rows(X, obs, W, u, delta, tp, p).mean(0) - psi_rows(X, obs, W, u, delta, tm, p).mean(0)) / (2 * h)
    return A


# fitted objects
class FrozenFit:
    """A fitted estimator in its estimating-equation representation with weights held at their fitted values.
    method='v3' fits the two-stage estimator with `cfg_overrides` (pass ru_shap.estimators.V4A for v4a);
    any other value fits classical ML by EM."""

    def __init__(self, X, method="v3", cfg_overrides=None):
        self.X = X
        self.obs = ~np.isnan(X)
        n, p = X.shape
        self.p = p
        if method == "v3":
            comps, info = ru_v3_estimate(X, return_info=True, **(cfg_overrides or {}))
            cfg = V3Config(**(cfg_overrides or {}))
            mu, S = comps[0]
            self.c_row = cfg.c_row(p)
            self.W, self.u = info["W"], info["u"]
            kap = np.array([cfg.kappa(int(k)) if k > 0 else 1.0 for k in self.obs.sum(1)])
            self.delta = (1 - kap)[:, None] * info["V"]         # E-step correction.
            self.cfg = cfg
            self.theta_em = pack(info["mu_em"], info["Sigma_em"])   # estimating-equation solution (before c_row)
            self.stage1 = {k: info[k] for k in info if k.startswith("s1_")} if "s1_W" in info else None
            self.mu1_final = mu1 = None
            if self.stage1 is not None:
                # Stage-1 output as used by Stage 2 (after consistency scaling and PD/ridge)
                from .two_stage import _make_pd
                s1 = self.stage1
                self.theta1_em = pack(s1["s1_mu"], s1["s1_Sigma_em"])
                self.theta1_final = pack(s1["s1_mu"], _make_pd(s1["s1_Sigma_em"] / s1["s1_cons"], 1e-6))
            self.theta = pack(mu, S)
        else:  # classical ML via EM
            from .robust_utils import em_gaussian
            mu, S = em_gaussian(X)
            self.c_row = 1.0
            self.W = self.obs.astype(float)
            self.u = np.ones(n)
            self.delta = np.zeros((n, p))
            self.cfg = None
            self.theta_em = pack(mu, S)
            self.theta = pack(mu, S)
        self.method = method

    @staticmethod
    def _condvars(X, obs, W, mu, S):
        n, p = X.shape
        V = np.zeros((n, p))
        T = (W >= 0.5) & obs
        for i in range(n):
            t = np.flatnonzero(T[i])
            for j in np.flatnonzero(obs[i]):
                tt = t[t != j]
                if tt.size == 0:
                    V[i, j] = S[j, j]
                else:
                    b = np.linalg.solve(S[np.ix_(tt, tt)], S[tt, j])
                    V[i, j] = max(S[j, j] - S[j, tt] @ b, 1e-12)
        return V

    def scale_jac(self):
        """d theta_final / d theta_em  (Sigma_final = Sigma_em / c_row)."""
        d = self.theta.size
        D = np.ones(d)
        D[self.p:] = 1.0 / self.c_row
        return np.diag(D)

    def psi(self, theta_em=None):
        return psi_rows(self.X, self.obs, self.W, self.u, self.delta,
                        self.theta_em if theta_em is None else theta_em, self.p)

    def A(self):
        if not hasattr(self, "_A"):
            self._A = jac_psibar(self.X, self.obs, self.W, self.u, self.delta, self.theta_em, self.p)
        return self._A


def sandwich_cov(fit):
    """Covariance of theta_final."""
    n = fit.X.shape[0]
    P = fit.psi()
    B = P.T @ P / n
    Ai = np.linalg.pinv(fit.A())
    V = Ai @ B @ Ai.T / n
    D = fit.scale_jac()
    return D @ V @ D.T


def joint_cov(fit_a, fit_b):
    """Joint covariance of (theta_a, theta_b) from stacked estimating equations on the same rows."""
    n = fit_a.X.shape[0]
    Pa, Pb = fit_a.psi(), fit_b.psi()
    P = np.hstack([Pa, Pb])
    B = P.T @ P / n
    da = Pa.shape[1]
    Ainv = np.zeros((2 * da, 2 * da))
    Ainv[:da, :da] = np.linalg.pinv(fit_a.A())
    Ainv[da:, da:] = np.linalg.pinv(fit_b.A())
    V = Ainv @ B @ Ainv.T / n
    D = np.zeros((2 * da, 2 * da))
    D[:da, :da] = fit_a.scale_jac()
    D[da:, da:] = fit_b.scale_jac()
    return D @ V @ D.T


# critical values
_T = np.concatenate([np.linspace(0, 10, 2001), np.linspace(10.01, 200, 500)])


def _cv_scalar(t, alpha=0.05):
    f = lambda c: norm.cdf(c - t) - norm.cdf(-c - t) - (1 - alpha)
    return brentq(f, 0, t + 10)


_CV = np.array([_cv_scalar(t) for t in _T])


def cv_bias_aware(t, alpha=0.05):
    if alpha != 0.05:
        return np.vectorize(lambda s: _cv_scalar(s, alpha))(t)
    t = np.asarray(t, float)
    out = np.interp(t, _T, _CV)
    big = t > _T[-1]
    out[big] = t[big] + norm.ppf(1 - alpha)
    return out


def robustness_value(phi, se, G, alpha=0.05, eps_max=0.5):
    """Largest eps for which the interval with B = eps * G excludes zero."""
    out = np.zeros_like(phi)
    for i, (f, s, g) in enumerate(zip(np.abs(phi), se, G)):
        h = lambda e: f - cv_bias_aware(np.array([e * g / s]))[0] * s
        if h(0) <= 0:
            out[i] = 0.0
        elif h(eps_max) > 0:
            out[i] = eps_max
        else:
            out[i] = brentq(h, 0, eps_max)
    return out


# Stage-2 weights at perturbed Stage-1 parameters.
def weights_at(fit, theta_final):
    """Cell weights, row weights and Fisher-correction terms recomputed at theta (trusted-set structure held
    fixed: cells dropped by the greedy step stay dropped).  Smooth in theta -> enters dpsi/dtheta."""
    from .two_stage import wilson_hilferty, b_hard
    p, cfg = fit.p, fit.cfg
    mu, S = unpack(theta_final, p)
    X, obs = fit.X, fit.obs
    T = obs & (fit.W > 0) & (fit.u[:, None] > 0)
    n = X.shape[0]
    W = np.zeros((n, p)); u = np.zeros(n); V = np.zeros((n, p))
    alive = fit.u > 0
    k_all = obs.sum(1)
    key = np.concatenate([T, k_all[:, None]], axis=1)
    pats, inv = np.unique(key[alive], axis=0, return_inverse=True)
    inv = inv.ravel(); aidx = np.flatnonzero(alive)
    for g, pk in enumerate(pats):
        rows = aidx[inv == g]
        t = np.flatnonzero(pk[:p].astype(bool)); k = int(pk[p])
        if t.size == 0:
            continue
        Th = np.linalg.inv(S[np.ix_(t, t)])
        D = X[np.ix_(rows, t)] - mu[t]
        TD = D @ Th
        r = TD / np.sqrt(np.diag(Th))
        d2 = np.einsum("ij,ij->i", TD, D)
        W[np.ix_(rows, t)] = cfg.cell_w(r.ravel(), k).reshape(r.shape)
        V[np.ix_(rows, t)] = 1.0 / np.diag(Th)
        u[rows] = cfg.row_w(wilson_hilferty(d2, t.size))
    # dropped observed cells keep w = 0 and their stored conditional variance
    kap = np.array([cfg.kappa(int(k)) if k > 0 else 1.0 for k in k_all])
    kapm = np.repeat(kap[:, None], p, axis=1)
    drop = obs & ~T
    V[drop] = fit.delta[drop] / np.maximum(1 - kapm[drop], 1e-12)
    return W, u, (1 - kap)[:, None] * V


# two-step (Stage-1 -> Stage-2) stacked sandwich
def psi_stage2_given(fit, theta1_final, theta2_em):
    W, u, dl = weights_at(fit, theta1_final)
    return psi_rows(fit.X, fit.obs, W, u, dl, theta2_em, fit.p)


def twostep_cov(fit, rel=1e-5):
    """Two-step sandwich covariance of the final estimate.
    Stage-1 row selection and flags are held fixed; their variability is omitted.
    """
    s1 = fit.stage1
    p, n = fit.p, fit.X.shape[0]
    d = fit.theta_em.size
    P2 = fit.psi()
    P1 = psi_rows(fit.X, fit.obs, s1["s1_W"], s1["s1_u"], s1["s1_delta"], fit.theta1_em, p)
    A11 = jac_psibar(fit.X, fit.obs, s1["s1_W"], s1["s1_u"], s1["s1_delta"], fit.theta1_em, p)
    A22 = fit.A()
    # d theta1_final / d theta1_em (Sigma scaled by 1/cons)
    Dc = np.ones(d); Dc[p:] = 1.0 / s1["s1_cons"]
    A21 = np.zeros((d, d))
    t1 = fit.theta1_final
    for a in range(d):
        h = rel * max(1.0, abs(t1[a]))
        tp, tm = t1.copy(), t1.copy(); tp[a] += h; tm[a] -= h
        A21[:, a] = -(psi_stage2_given(fit, tp, fit.theta_em).mean(0) - psi_stage2_given(fit, tm, fit.theta_em).mean(0)) / (2 * h)
    A21 = A21 * Dc[None, :]                     # chain rule to theta1_em coordinates
    A = np.block([[A22, A21], [np.zeros((d, d)), A11]])
    P = np.hstack([P2, P1])
    B = P.T @ P / n
    Ai = np.linalg.pinv(A)
    V = (Ai @ B @ Ai.T / n)[:d, :d]
    D = fit.scale_jac()
    fit._twostep = dict(A=A, P=P)
    return D @ V @ D.T


def joint_cov_twostep(fit_cl, fit_v3):
    """Joint covariance of (theta_cl, theta_v3) with v3 treated as a two-step estimator."""
    if not hasattr(fit_v3, "_twostep"):
        twostep_cov(fit_v3)
    n = fit_cl.X.shape[0]
    d = fit_cl.theta.size
    A2, P2 = fit_v3._twostep["A"], fit_v3._twostep["P"]
    Pc = fit_cl.psi()
    P = np.hstack([Pc, P2]); B = P.T @ P / n
    A = np.zeros((3 * d, 3 * d)); A[:d, :d] = fit_cl.A(); A[d:, d:] = A2
    Ai = np.linalg.pinv(A)
    V = (Ai @ B @ Ai.T / n)[:2 * d, :2 * d]
    D = np.zeros((2 * d, 2 * d)); D[:d, :d] = fit_cl.scale_jac(); D[d:, d:] = fit_v3.scale_jac()
    return D @ V @ D.T
