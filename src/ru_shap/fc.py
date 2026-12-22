"""RU-SHAP-C, the consistency-corrected variant of RU-SHAP.

Uses pattern-specific trimming and taper constants, hard cell flags and
the single-cell kappa correction. Row scaling is applied to the observed-data
part of completed second moments. The joint cell and row rule may still
introduce scatter bias; Fisher consistency of the full estimator is not established.
"""

import numpy as np
from scipy.stats import chi2, norm
from scipy import integrate

from .robust_utils import robust_start
from .two_stage import _loo, _cond, wilson_hilferty, b_hard, taper, _make_pd

FC_DEFAULT = dict(alpha1=0.05, alpha2=0.01, row_a=float(norm.ppf(0.975)), row_b=float(norm.ppf(0.99)),
                  h_frac=0.75, n_csteps=8, max_flag_frac=0.5, ridge=1e-6, inner_iter=200, tol=1e-7,
                  row_weights=True, cell_rule=True, consistency=True)


def kappa_hard(k, alpha):
    b = b_hard(k, alpha)
    return 1 - 2 * b * norm.pdf(b)


def wh_inv(z, k):
    """D^2 value whose Wilson-Hilferty z equals z (k dof)."""
    return k * (z * np.sqrt(2 / (9 * k)) + 1 - 2 / (9 * k)) ** 3


_CK = {}


def c_taper(k, a, b):
    key = ("t", k, round(a, 6), round(b, 6))
    if key not in _CK:
        lo, hi = max(wh_inv(a, k), 0), max(wh_inv(b, k), 0)
        def u(d2):
            return taper(np.array([wilson_hilferty(d2, k)]), a, b)[0]
        num = k * chi2.cdf(lo, k + 2) + integrate.quad(lambda t: u(t) * t * chi2.pdf(t, k), lo, hi, limit=200)[0]
        den = chi2.cdf(lo, k) + integrate.quad(lambda t: u(t) * chi2.pdf(t, k), lo, hi, limit=200)[0]
        _CK[key] = num / (k * den)
    return _CK[key]


def c_trim(k, q):
    t = max(wh_inv(q, k), 1e-12)
    return chi2.cdf(t, k + 2) / chi2.cdf(t, k)


def detect_cells(x, obs, mu, S, alpha, max_flag_frac):
    """Greedy hard cell flags driven by cell residuals only; restoration pass.  Returns (flag mask, rejected)."""
    k = int(obs.sum())
    T = obs.copy()
    if k == 0:
        return T & False, True
    cut = b_hard(k, alpha)
    dropped = []
    while T.sum() >= 1:
        t = np.flatnonzero(T)
        r, _, _ = _loo(x[t], mu[t], S[np.ix_(t, t)])
        j = int(np.argmax(np.abs(r)))
        if abs(r[j]) > cut:
            T[t[j]] = False
            dropped.append(t[j])
            continue
        break
    for j in dropped:
        rj, _ = _cond(x, j, T, mu, S)
        if abs(rj) <= cut:
            T[j] = True
    F = obs & ~T
    return F, F.sum() > max_flag_frac * k


def row_info(X, obs, mu, S, alpha, cfg):
    """Flags, kept-set distances, conditional variances of tested cells (given other kept cells)."""
    n, p = X.shape
    Xz = np.where(obs, X, 0.0)
    F = np.zeros((n, p), bool)
    rej = np.zeros(n, bool)
    z = np.full(n, np.inf)
    kk = np.zeros(n, int)
    V = np.zeros((n, p))
    for i in range(n):
        if cfg["cell_rule"]:
            F[i], rej[i] = detect_cells(Xz[i], obs[i], mu, S, alpha, cfg["max_flag_frac"])
        T = obs[i] & ~F[i]
        t = np.flatnonzero(T)
        kk[i] = t.size
        if t.size:
            r, v, d2 = _loo(Xz[i, t], mu[t], S[np.ix_(t, t)])
            V[i, t] = v
            z[i] = wilson_hilferty(d2, t.size)
        for j in np.flatnonzero(F[i]):
            _, V[i, j] = _cond(Xz[i], j, T, mu, S)
        if t.size == 0:
            rej[i] = True
    return F, rej, z, kk, V


def fc_em(X, obs, F, u, ck, delta, mu, S, max_iter, tol):
    """Weighted EM for  sum_i u_i [ (xt-mu)(xt-mu)'/c_i + C_i + diag(delta_i) - Sigma ] = 0,  sum u_i (xt - mu) = 0."""
    n, p = X.shape
    T = obs & ~F
    keep = u > 0
    Xz = np.where(obs, X, 0.0)
    key = np.concatenate([T, np.round(ck, 10)[:, None]], 1)
    pats, inv = np.unique(key[keep], axis=0, return_inverse=True)
    inv = inv.ravel()
    kidx = np.flatnonzero(keep)
    groups = [kidx[inv == g] for g in range(len(pats))]
    U = u[keep].sum()
    dsum = (u[:, None] * np.where(obs, delta, 0.0)).sum(0)
    for it in range(max_iter):
        s1 = np.zeros(p)
        rows_xt = []
        for pk, rows in zip(pats, groups):
            o = pk[:p].astype(bool); m = ~o
            Xg = Xz[rows].copy()
            if o.any() and m.any():
                B = np.linalg.solve(S[np.ix_(o, o)], S[np.ix_(o, m)]).T
                Xg[:, m] = mu[m] + (Xg[:, o] - mu[o]) @ B.T
                C = S[np.ix_(m, m)] - B @ S[np.ix_(o, m)]
            elif m.any():
                Xg[:, m] = mu[m]; C = S[np.ix_(m, m)]
            else:
                C = np.zeros((0, 0))
            rows_xt.append((rows, Xg, m, C, pk[p]))
            s1 += u[rows] @ Xg
        mu_new = s1 / U
        s2 = np.zeros((p, p))
        for rows, Xg, m, C, c in rows_xt:
            D = Xg - mu_new
            s2 += (D * u[rows, None]).T @ D / c
            if m.any():
                s2[np.ix_(m, m)] += u[rows].sum() * C
        s2[np.diag_indices(p)] += dsum
        S_new = (s2 + s2.T) / (2 * U)
        delta_ch = np.max(np.abs(mu_new - mu)) + np.max(np.abs(S_new - S))
        mu, S = mu_new, S_new
        if delta_ch < tol:
            return mu, S, True
    return mu, S, False


def ru_fc_estimate(X, seed=0, return_info=False, init=None, **kw):
    cfg = dict(FC_DEFAULT, **kw)
    n, p = X.shape
    obs = ~np.isnan(X)
    info = {}
    # Stage 1: cell-filtered concentration steps with exact trimming constants
    if init is None:
        mu, S = robust_start(X)
        S = _make_pd(S, 1e-6)
        h = int(np.ceil(cfg["h_frac"] * n))
        q = norm.ppf(cfg["h_frac"])
        keep_old = None
        for step in range(cfg["n_csteps"]):
            F, rej, z, kk, V = row_info(X, obs, mu, S, cfg["alpha1"], cfg)
            zz = np.where(rej, np.inf, z)
            keep = np.sort(np.argsort(zz)[:h])
            u = np.zeros(n); u[keep] = 1.0
            ck = np.array([c_trim(max(k, 1), q) if cfg["consistency"] else 1.0 for k in kk])
            kap = np.array([kappa_hard(max(int(k), 1), cfg["alpha1"]) for k in obs.sum(1)])
            delta = ((1 - kap)[:, None] * V) if (cfg["consistency"] and cfg["cell_rule"]) else np.zeros((n, p))
            mu, S, _ = fc_em(X, obs, F, u, ck, delta, mu, S, 100, 1e-6)
            S = _make_pd(S, cfg["ridge"])
            if keep_old is not None and np.array_equal(keep, keep_old):
                info["start_converged"] = True
                break
            keep_old = keep
        else:
            info["start_converged"] = False
        info["start_steps"] = step + 1
    else:
        mu, S = init[0].copy(), init[1].copy()
    info["mu1"], info["S1"] = mu.copy(), S.copy()
    # Stage 2: one reweighting step
    F, rej, z, kk, V = row_info(X, obs, mu, S, cfg["alpha2"], cfg)
    if cfg["row_weights"]:
        u = np.where(rej | ~np.isfinite(z), 0.0, taper(np.where(np.isfinite(z), z, 99), cfg["row_a"], cfg["row_b"]))
        ck = np.array([c_taper(max(k, 1), cfg["row_a"], cfg["row_b"]) if cfg["consistency"] else 1.0 for k in kk])
    else:
        u = np.where(rej, 0.0, 1.0)
        ck = np.ones(n)
    kap = np.array([kappa_hard(max(int(k), 1), cfg["alpha2"]) for k in obs.sum(1)])
    delta = ((1 - kap)[:, None] * V) if (cfg["consistency"] and cfg["cell_rule"]) else np.zeros((n, p))
    mu, S, conv = fc_em(X, obs, F, u, ck, delta, mu, S, cfg["inner_iter"], cfg["tol"])
    S = _make_pd(S, cfg["ridge"])
    if not np.all(np.isfinite(S)):
        raise FloatingPointError("non-finite Sigma")
    info.update(inner_converged=conv, cell_flags=obs & (F | (u[:, None] < 0.5)), row_flags=u < 0.5, u=u, F=F, ck=ck,
                delta=delta, kk=kk)
    return ([(mu, S)], info) if return_info else [(mu, S)]
