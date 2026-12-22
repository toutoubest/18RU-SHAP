"""Two-stage robust location and scatter estimation with missing values.

Stage 1 uses a robust start and cell-filtered concentration steps.
Stage 2 holds the cell and row weights fixed while fitting weighted EM,
with a single-cell correction and row-taper scaling. See estimators.V4A
for the RU-SHAP configuration.
"""
import numpy as np
from scipy.stats import chi2, norm
from scipy import integrate

from . import config
from .robust_utils import robust_start


# weight functions
def b_hard(k, alpha):
    return float(np.sqrt(chi2.ppf(1 - alpha / max(k, 1), 1)))


def taper(t, a, b):
    """1 for t<=a, Tukey-biweight-shaped decrease to 0 at b."""
    t = np.asarray(t, float)
    out = np.ones_like(t)
    if b <= a:
        return (t <= a).astype(float)
    mid = (t > a) & (t < b)
    out[mid] = (1 - ((t[mid] - a) / (b - a)) ** 2) ** 2
    out[t >= b] = 0.0
    return out


def wilson_hilferty(d2, k):
    k = max(k, 1)
    return ((d2 / k) ** (1 / 3) - (1 - 2 / (9 * k))) / np.sqrt(2 / (9 * k))


class V3Config:
    def __init__(self, **kw):
        c = dict(config.RU_V3)
        c.update(kw)
        self.__dict__.update(c)
        self._kappa = {}
        self._crow = None

    def cell_w(self, r, k):
        a = np.abs(r)
        if self.cell_weight == "hard":
            return (a <= b_hard(k, self.alpha_cell)).astype(float)
        if self.cell_weight == "biweight":
            return taper(a, self.soft_a, b_hard(k, self.alpha_soft_end))
        if self.cell_weight == "huber":
            return np.minimum(1.0, self.soft_a / np.maximum(a, 1e-12))
        raise ValueError(self.cell_weight)

    def flag_cut(self, k):
        """cutoff beyond which a cell is removed from the trusted set in the greedy step."""
        if self.cell_weight == "hard":
            return b_hard(k, self.alpha_cell)
        if self.cell_weight == "biweight":
            return b_hard(k, self.alpha_soft_end)
        return np.inf  # huber never removes cells

    def kappa(self, k):
        """kappa(k) = E[w(R) R^2] + E[1 - w(R)], R ~ N(0, 1) (Proposition 4 of the paper)."""
        if k not in self._kappa:
            f1 = lambda r: self.cell_w(np.array([r]), k)[0] * r * r * norm.pdf(r)
            f2 = lambda r: (1 - self.cell_w(np.array([r]), k)[0]) * norm.pdf(r)
            pts = [self.soft_a, b_hard(k, self.alpha_cell), b_hard(k, self.alpha_soft_end)]
            e1 = 2 * integrate.quad(f1, 0, 12, points=pts, limit=200)[0]
            e2 = 2 * integrate.quad(f2, 0, 12, points=pts, limit=200)[0]
            self._kappa[k] = e1 + e2
        return self._kappa[k]

    def row_w(self, z):
        if not self.row_weights:
            return np.ones_like(np.asarray(z, float))
        return taper(z, self.row_a, self.row_b)

    def c_row(self, p):
        """Row-taper consistency constant E[u D^2] / (p E[u]) for complete chi2_p rows (fixed-seed Monte Carlo)."""
        if self._crow is None or self._crow[0] != p:
            if not self.row_weights:
                self._crow = (p, 1.0)
            else:
                D2 = chi2.rvs(p, size=400000, random_state=12345)
                u = self.row_w(wilson_hilferty(D2, p))
                self._crow = (p, float(np.sum(u * D2) / (p * np.sum(u))))
        return self._crow[1]


# reliability step
def _loo(xT, muT, SigTT):
    Th = np.linalg.inv(SigTT)
    d = xT - muT
    Td = Th @ d
    dg = np.diag(Th)
    return Td / np.sqrt(dg), 1.0 / dg, float(d @ Td)


def _cond(x, j, T, mu, Sigma):
    if not T.any():
        return (x[j] - mu[j]) / np.sqrt(Sigma[j, j]), Sigma[j, j]
    t = np.flatnonzero(T)
    b = np.linalg.solve(Sigma[np.ix_(t, t)], Sigma[t, j])
    v = max(Sigma[j, j] - Sigma[j, t] @ b, 1e-12)
    return (x[j] - mu[j] - (x[t] - mu[t]) @ b) / np.sqrt(v), v


def reliability_row(x, obs, mu, Sigma, cfg):
    """Returns cell weights w (p,), cond. variances v (p,), row weight u, row z, rejected flag."""
    p = len(x)
    k = int(obs.sum())
    w = np.zeros(p)
    v = np.zeros(p)
    if k == 0:
        return w, v, 0.0, np.nan, True
    cut = cfg.flag_cut(k)
    T = obs.copy()
    dropped = []
    while T.sum() >= 1:
        t = np.flatnonzero(T)
        r, _, d2 = _loo(x[t], mu[t], Sigma[np.ix_(t, t)])
        z = wilson_hilferty(d2, t.size)
        j = int(np.argmax(r ** 2))
        if abs(r[j]) > cut or (cfg.row_weights and z > cfg.row_b):
            T[t[j]] = False
            dropped.append(t[j])
            continue
        break
    if len(dropped) > cfg.max_flag_frac * k:
        return w, v, 0.0, np.inf, True
    for j in dropped:                                  # restoration
        r_j, _ = _cond(x, j, T, mu, Sigma)
        if abs(r_j) <= cut:
            T2 = T.copy(); T2[j] = True
            t2 = np.flatnonzero(T2)
            _, _, d2 = _loo(x[t2], mu[t2], Sigma[np.ix_(t2, t2)])
            if not cfg.row_weights or wilson_hilferty(d2, t2.size) <= cfg.row_b:
                T = T2
    t = np.flatnonzero(T)
    if t.size:
        r_t, v_t, d2 = _loo(x[t], mu[t], Sigma[np.ix_(t, t)])
        w[t] = cfg.cell_w(r_t, k)
        v[t] = v_t
        z = wilson_hilferty(d2, t.size)
    else:
        z = np.inf
    for j in np.flatnonzero(obs & ~T):
        _, v[j] = _cond(x, j, T, mu, Sigma)            # w = 0 for dropped cells
    u = float(cfg.row_w(np.array([z]))[0]) if np.isfinite(z) else 0.0
    return w, v, u, z, False


# weighted EM
def weighted_em(X, obs, W, u, mu, Sigma, max_iter, tol, delta=None):
    n, p = X.shape
    keep = u > 0
    Xz = np.where(obs, X, 0.0)
    trusted = (W >= 1.0 - 1e-12) & obs
    frac = (W > 1e-12) & (W < 1.0 - 1e-12) & obs
    simple = keep & ~frac.any(1)
    pats, inv = np.unique(trusted[simple], axis=0, return_inverse=True)
    inv = inv.ravel()
    simple_idx = np.flatnonzero(simple)
    groups = [simple_idx[inv == g] for g in range(len(pats))]
    complex_idx = np.flatnonzero(keep & frac.any(1))
    U = u.sum()
    # Single-cell correction to the completed second moments.
    dsum = np.zeros(p) if delta is None else (u[:, None] * np.where(obs, delta, 0.0)).sum(0)
    for it in range(max_iter):
        sx = np.zeros(p)
        sxx = np.zeros((p, p))
        for pat, rows in zip(pats, groups):
            ug = u[rows]
            Xg = Xz[rows].copy()
            if pat.all():
                sx += ug @ Xg
                sxx += (Xg * ug[:, None]).T @ Xg
                continue
            o, m = pat, ~pat
            if o.any():
                B = np.linalg.solve(Sigma[np.ix_(o, o)], Sigma[np.ix_(o, m)]).T
                Xg[:, m] = mu[m] + (Xg[:, o] - mu[o]) @ B.T
                Cmm = Sigma[np.ix_(m, m)] - B @ Sigma[np.ix_(o, m)]
            else:
                Xg[:, m] = mu[m]
                Cmm = Sigma[np.ix_(m, m)]
            sx += ug @ Xg
            sxx += (Xg * ug[:, None]).T @ Xg
            sxx[np.ix_(m, m)] += ug.sum() * Cmm
        for i in complex_idx:
            o = trusted[i]
            m = ~o
            x = Xz[i].copy()
            C = np.zeros((p, p))
            if o.any():
                B = np.linalg.solve(Sigma[np.ix_(o, o)], Sigma[np.ix_(o, m)]).T
                mm = mu[m] + (x[o] - mu[o]) @ B.T
                Cmm = Sigma[np.ix_(m, m)] - B @ Sigma[np.ix_(o, m)]
            else:
                mm, Cmm = mu[m], Sigma[np.ix_(m, m)]
            wm = np.where(obs[i, m], W[i, m], 0.0)
            xm_obs = x[m]
            xt = wm * xm_obs + (1 - wm) * mm
            x[m] = xt
            Ct = np.outer(1 - wm, 1 - wm) * Cmm
            np.fill_diagonal(Ct, (1 - wm) * np.diag(Cmm) + wm * (1 - wm) * (xm_obs - mm) ** 2)
            C[np.ix_(m, m)] = Ct
            sx += u[i] * x
            sxx += u[i] * (np.outer(x, x) + C)
        sxx[np.diag_indices(p)] += dsum
        mu_new = sx / U
        S_new = sxx / U - np.outer(mu_new, mu_new)
        S_new = (S_new + S_new.T) / 2
        delta = np.max(np.abs(mu_new - mu)) + np.max(np.abs(S_new - Sigma))
        mu, Sigma = mu_new, S_new
        if delta < tol:
            return mu, Sigma, it + 1, True
    return mu, Sigma, max_iter, False


def _make_pd(S, ridge):
    S = (S + S.T) / 2
    w, V = np.linalg.eigh(S)
    floor = max(ridge * np.mean(np.diag(S)), 1e-10)
    if w.min() < floor:
        S = (V * np.maximum(w, floor)) @ V.T
    return S + ridge * np.mean(np.diag(S)) * np.eye(len(S))


def trimmed_start(X, h_frac=0.75, n_csteps=8, cfg=None):
    """Cell-filtered concentration steps retaining the h rows with smallest adjusted distances."""
    from .robust_utils import em_gaussian
    cfg = cfg or V3Config()
    cfg_cell = V3Config(**{**{k: getattr(cfg, k) for k in config.RU_V3}, "row_weights": False,
                           "cell_weight": "hard", "max_flag_frac": 1.0})
    mu, Sigma = robust_start(X)
    Sigma = _make_pd(Sigma, 1e-6)
    n, p = X.shape
    obs = ~np.isnan(X)
    Xz = np.where(obs, X, 0.0)
    h = int(np.ceil(h_frac * n))
    keep_old = None
    for _ in range(n_csteps):
        z = np.full(n, np.inf)
        Vc = np.zeros((n, p))
        Wc = np.zeros((n, p))
        for i in range(n):
            Wc[i], Vc[i], _, _, _ = reliability_row(Xz[i], obs[i], mu, Sigma, cfg_cell)
            T = obs[i] & (Wc[i] > 0.5)
            t = np.flatnonzero(T)
            if t.size:
                d = X[i, t] - mu[t]
                z[i] = wilson_hilferty(float(d @ np.linalg.solve(Sigma[np.ix_(t, t)], d)), t.size)
        keep = np.sort(np.argsort(z)[:h])
        u = np.zeros(n); u[keep] = 1.0
        kap = np.array([cfg_cell.kappa(int(k)) if k > 0 else 1.0 for k in obs.sum(1)])
        mu, Sigma, _, _ = weighted_em(X, obs, Wc, u, mu, Sigma, 100, 1e-6, (1 - kap)[:, None] * Vc)
        Sigma_em1 = Sigma.copy()
        # Trimming scale correction.
        q = norm.ppf(h / n)
        D2 = chi2.rvs(p, size=200000, random_state=7)
        cons = np.mean(D2[wilson_hilferty(D2, p) <= q]) / p
        Sigma = _make_pd(Sigma / cons, 1e-6)
        steps = _ + 1
        # Save Stage-1 quantities for the sandwich.
        s1 = dict(s1_W=Wc, s1_u=u, s1_delta=(1 - kap)[:, None] * Vc, s1_mu=mu, s1_Sigma_em=Sigma_em1, s1_cons=cons)
        if keep_old is not None and np.array_equal(keep, keep_old):
            return mu, Sigma, dict(start_converged=True, start_steps=steps, **s1)
        keep_old = keep
    return mu, Sigma, dict(start_converged=False, start_steps=n_csteps, **s1)


def ru_v3_estimate(X, seed=0, init=None, return_info=False, **overrides):
    """Fit the two-stage estimator to X (NaN denotes missing data). Returns [(mu, Sigma)]."""
    cfg = V3Config(**overrides)
    n, p = X.shape
    obs = ~np.isnan(X)
    Xz = np.where(obs, X, 0.0)
    info = dict(outer=0, inner_converged=True, converged=False, start_converged=True, start_steps=0)
    if init is not None:
        mu, Sigma = init[0].copy(), init[1].copy()
    elif cfg.start == "trimmed":
        mu, Sigma, sinfo = trimmed_start(X, cfg.h_frac, cfg=cfg)
        info.update(sinfo)
    else:
        mu, Sigma = robust_start(X)
    Sigma = _make_pd(Sigma, cfg.ridge)
    W_old = u_old = None
    for outer in range(cfg.outer_iter):
        W = np.zeros((n, p))
        V = np.zeros((n, p))
        u = np.zeros(n)
        Z = np.zeros(n)
        rej = np.zeros(n, bool)
        for i in range(n):
            W[i], V[i], u[i], Z[i], rej[i] = reliability_row(Xz[i], obs[i], mu, Sigma, cfg)
        delta = None
        if cfg.consistency:
            kap = np.array([cfg.kappa(int(k)) if k > 0 else 1.0 for k in obs.sum(1)])
            delta = (1 - kap)[:, None] * V
        mu, Sigma, nit, conv = weighted_em(X, obs, W, u, mu, Sigma, cfg.inner_iter, cfg.tol, delta)
        info["inner_converged"] &= conv
        info["mu_em"], info["Sigma_em"], info["V"] = mu.copy(), Sigma.copy(), V   # used by inference.FrozenFit
        if cfg.consistency:
            Sigma = Sigma / cfg.c_row(p)
        Sigma = _make_pd(Sigma, cfg.ridge)
        info["outer"] = outer + 1
        # Stop when flags stabilize.
        if W_old is not None and np.sum(np.abs(W - W_old) > 0.5) <= cfg.conv_frac * n * p \
                and np.sum(np.abs(u - u_old) > 0.5) <= max(cfg.conv_frac * n, 0) \
                and np.max(np.abs(W - W_old)) < 0.6:
            info["converged"] = True
            break
        W_old, u_old = W, u
    if not np.all(np.isfinite(Sigma)):
        raise FloatingPointError("non-finite Sigma")
    info.update(cell_flags=obs & ((W < 0.5) | (u[:, None] < 0.5)), row_flags=u < 0.5, W=W, u=u)
    if return_info:
        return [(mu, Sigma)], info
    return [(mu, Sigma)]
