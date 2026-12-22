"""Numerical checks of the theoretical identities. Writes results to results/math_checks.txt."""
import os, sys
import numpy as np
from scipy.stats import norm, chi2
from scipy.optimize import minimize
from scipy.integrate import quad

from ru_shap.conditional_shap import exact_shap
from ru_shap.functions import make_function
from ru_shap.inference import cv_bias_aware

rng = np.random.default_rng(20261127)
out = []
def log(s):
    print(s); out.append(s)

def rand_cov(p, rng):
    A = rng.normal(size=(p, p)); S = A @ A.T + 0.5 * np.eye(p)
    return S

# 1. Non-identification: sup density ratio M(delta, c) = c^{-p/2} exp(|Sigma^{-1/2} delta|^2 / (2(1-c)))
p = 3
S0 = rand_cov(p, rng); mu0 = np.zeros(p)
worst = 0
for _ in range(20):
    c = rng.uniform(0.5, 0.99); d = rng.normal(size=p) * 0.3
    L = np.linalg.cholesky(S0); dz = np.linalg.solve(L, d)
    M_formula = c ** (-p / 2) * np.exp(dz @ dz / (2 * (1 - c)))
    S1i = np.linalg.inv(c * S0); S0i = np.linalg.inv(S0)
    neglog = lambda x: -(-0.5 * (x - d) @ S1i @ (x - d) + 0.5 * x @ S0i @ x - p / 2 * np.log(c))
    r = minimize(neglog, d / (1 - c), method="BFGS")
    worst = max(worst, abs(np.exp(-r.fun) / M_formula - 1))
log(f"[1] non-identification: max rel. error of closed-form sup density ratio = {worst:.2e}")
# observational equivalence: Q' >= 0 when M <= (1-eps)/(1-2eps); check eps = 0.05 with c=.995, small delta
eps = 0.05; c = 0.995; d = np.array([0.02, 0, 0]); dz = np.linalg.solve(np.linalg.cholesky(S0), d)
M = c ** (-p / 2) * np.exp(dz @ dz / (2 * (1 - c)))
log(f"    eps=0.05, c=0.995, |delta|=0.02: M = {M:.4f} <= (1-eps)/(1-2eps) = {(1-eps)/(1-2*eps):.4f}: {M <= (1-eps)/(1-2*eps)}")

# 2. Proposition 3 (incomplete-row elliptical weighting), hard trimming, k=3 of p=5, by Monte Carlo
p, k, t = 5, 3, chi2.ppf(0.9, 3)
S = rand_cov(p, rng); mu = rng.normal(size=p); O = np.arange(k); Mi = np.arange(k, p)
X = rng.multivariate_normal(mu, S, size=2_000_000)
dO = X[:, O] - mu[O]; KO = np.linalg.inv(S[np.ix_(O, O)])
D2 = np.einsum("ij,jk,ik->i", dO, KO, dO); u = (D2 <= t).astype(float)
B = S[np.ix_(Mi, O)] @ KO; C = S[np.ix_(Mi, Mi)] - B @ S[np.ix_(O, Mi)]
xt = np.hstack([dO, dO @ B.T]); ck = chi2.cdf(t, k + 2) / chi2.cdf(t, k)
lhs = (xt * u[:, None]).T @ xt / (ck * u.sum()); lhs[np.ix_(Mi, Mi)] += C
log(f"[2] Prop 3: max |E[u(..)]/E[u] - Sigma| / max|Sigma| = {np.abs(lhs - S).max() / np.abs(S).max():.2e} (MC, n=2e6)")

# 3. Proposition 4: kappa for hard flags, kappa = 1 - 2 b phi(b), and moment identity by MC
b = np.sqrt(chi2.ppf(1 - 0.05 / 4, 1))
kap_int = quad(lambda r: r * r * norm.pdf(r), -b, b)[0] + 2 * norm.sf(b)
log(f"[3] Prop 4: kappa by quadrature {kap_int:.10f} vs 1-2b*phi(b) {1-2*b*norm.pdf(b):.10f}")
p = 3; S = rand_cov(p, rng); mu = rng.normal(size=p)
X = rng.multivariate_normal(mu, S, size=2_000_000); j = 0; o = [1, 2]
bj = np.linalg.solve(S[np.ix_(o, o)], S[o, j]); m = mu[j] + (X[:, o] - mu[o]) @ bj; v = S[j, j] - S[j, o] @ bj
R = (X[:, j] - m) / np.sqrt(v); w = (np.abs(R) <= b).astype(float)
zz = w * X[:, j] ** 2 + (1 - w) * (m ** 2 + v) - X[:, j] ** 2; lhs = zz.mean(); lse = zz.std() / np.sqrt(zz.size); rhs = -(1 - kap_int) * v
log(f"    second moment identity, E[w x^2+(1-w)(m^2+v)] - E[x^2]: lhs {lhs:.5f} (MC se {lse:.5f}) vs rhs {rhs:.5f}; mean of imputed {np.mean(w*X[:,j]+(1-w)*m):.5f} vs mu_j {mu[j]:.5f}")

# 4. Linear-f derivatives, scale invariance, remainder bound, Shapley efficiency
p = 4; f = make_function("linear", p)
S = rand_cov(p, rng); mu = rng.normal(size=p); x = rng.normal(size=p) * 2
ph, v0 = exact_shap(f, mu, S, x[None]); ph = ph.ravel(); v0 = float(np.ravel(v0)[0])
ph_c = exact_shap(f, mu, 3.7 * S, x[None])[0].ravel()
log(f"[4] scale invariance (linear f): max |phi(cS)-phi(S)| = {np.abs(ph_c-ph).max():.2e}")
v_full = f(x[None])[0]
log(f"    efficiency: |sum phi - (f(x) - E f)| = {abs(ph.sum() - (v_full - v0)):.2e}")
# remainder bound
from itertools import combinations
def v_lin(Sx, S_, mu_, bvec, x_):
    if len(Sx) == 0: return bvec @ mu_
    s = list(Sx); K = np.linalg.inv(S_[np.ix_(s, s)])
    return bvec @ (mu_ + S_[:, s] @ K @ (x_[s] - mu_[s]))
bvec = f.b.copy()
viol = 0; ratios = []
for trial in range(200):
    S = rand_cov(p, rng); mu = rng.normal(size=p); x = mu + rng.normal(size=p) * 2
    lam = np.linalg.eigvalsh(S).min()
    E = rng.normal(size=(p, p)); E = (E + E.T) / 2; D = E / np.linalg.norm(E, 2) * lam * rng.uniform(0.05, 0.5)
    for r_ in range(1, p):
        for Sx in combinations(range(p), r_):
            s = list(Sx); K = np.linalg.inv(S[np.ix_(s, s)]); rS = x[s] - mu[s]; BS = S[:, s] @ K
            dv = bvec @ (D[:, s] - BS @ D[np.ix_(s, s)]) @ K @ rS
            Rv = v_lin(Sx, S + D, mu, bvec, x) - v_lin(Sx, S, mu, bvec, x) - dv
            nD = np.linalg.norm(D, 2); lmS = np.linalg.eigvalsh(S[np.ix_(s, s)]).min()
            bound = np.linalg.norm(bvec) * np.linalg.norm(rS) * np.linalg.norm(K, 2) ** 2 * nD ** 2 * \
                (1 + (np.linalg.norm(S, 2) + nD) / (lmS - nD))
            viol += abs(Rv) > bound * (1 + 1e-9); ratios.append(bound / max(abs(Rv), 1e-300))
log(f"[4] remainder bound: violations {viol} / {len(ratios)}; median looseness bound/|R| = {np.median(ratios):.1f}")

# 5. AK critical value: coverage monotone in |t|, equality at t=B/SE; cv(t) <= z + t
ts = np.linspace(0, 6, 61); cvs = cv_bias_aware(ts)
cov_at = lambda c, t: norm.cdf(c - t) - norm.cdf(-c - t)
eq = max(abs(cov_at(c, t) - 0.95) for c, t in zip(cvs, ts))
mono = all(np.all(np.diff([cov_at(c, s) for s in np.linspace(0, t, 50)]) <= 1e-12) for c, t in zip(cvs, ts))
log(f"[5] AK lemma: max |coverage(cv(t), t) - .95| = {eq:.2e}; coverage non-increasing on [0,t]: {mono}; "
    f"cv(t) <= 1.96+t everywhere: {bool(np.all(cvs <= norm.ppf(.975) + ts + 1e-12))}")

from ru_shap.experiment_utils import repo_root
res = os.path.join(repo_root(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(res, exist_ok=True)
open(os.path.join(res, "math_checks.txt"), "w").write("\n".join(out) + "\n")
