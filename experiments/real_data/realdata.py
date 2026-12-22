"""Pima, Concrete and German Credit experiments.

Gaussian conditional SHAP for a fixed histogram gradient-boosting model.
Experiment A uses controlled corruption of the background sample; the reference
is an empirical benchmark, not population truth. Experiment B uses the observed
data with paired-bootstrap standard errors and sensitivity intervals.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pickle, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

from ru_shap.estimators import v4a, fc
from ru_shap.conditional_shap import shap_mc
from ru_shap.experiment_utils import repo_root
from ru_shap.envelope import FAMILY
from ru_shap.robust_utils import em_gaussian
from ru_shap.baselines import mcd, pairwise_cellwise
from ru_shap.contamination import contaminate
from ru_shap.missingness import apply_missing
from ru_shap.nongauss import gauss_mc_value, shapley_from_value
from ru_shap.inference import cv_bias_aware
from ru_shap.r_bridge import run_r_batch

RD_SEED = 91_919_191
DATA = os.path.join(repo_root(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
OUT = "results/realdata"
K_MC = 200


def load(name):
    if name == "pima":
        d = pd.read_csv(os.path.join(DATA, "pima.csv"), header=None)
        cols = ["pregnancies", "glucose", "blood_pressure", "skin", "insulin", "bmi", "pedigree", "age"]
        X = d.iloc[:, :8].astype(float).values; y = d.iloc[:, 8].values
        for j in [1, 2, 3, 4, 5]:
            X[X[:, j] == 0, j] = np.nan
        X[:, 0] = np.log1p(X[:, 0]); X[:, 4] = np.log(X[:, 4]); X[:, 6] = np.log(X[:, 6]); X[:, 7] = np.log(X[:, 7])
        task = "clf"
    elif name == "concrete":
        d = pd.read_csv(os.path.join(DATA, "concrete.csv"))
        cols = list(d.columns[:8])
        X = d.iloc[:, :8].astype(float).values; y = d.iloc[:, 8].values
        for j in [1, 2, 4]:
            X[:, j] = np.log1p(X[:, j])
        X[:, 7] = np.log(X[:, 7])
        task = "reg"
    else:
        d = pd.read_csv(os.path.join(DATA, "german.csv"), header=None)
        idx = [1, 4, 7, 10, 12, 15, 17]
        cols = ["duration", "amount", "installment_rate", "residence", "age", "n_credits", "n_dependents"]
        X = d.iloc[:, idx].astype(float).values; y = (d.iloc[:, 20].values == 2).astype(int)
        for j in [0, 1, 4]:
            X[:, j] = np.log(X[:, j])
        task = "clf"
    med = np.nanmedian(X, 0)
    mad = 1.4826 * np.nanmedian(np.abs(X - med), 0)
    mad[mad < 1e-8] = np.nanstd(X, 0)[mad < 1e-8]
    Xs = (X - med) / mad
    return Xs, y, cols, task


def model(Xs, y, task, seed=0):
    ok = ~np.isnan(Xs).any(1)
    if task == "reg":
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=seed).fit(Xs[ok], y[ok])
        return lambda X: m.predict(X)
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed).fit(Xs[ok], y[ok])
    def f(X):
        pr = np.clip(m.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(pr / (1 - pr))
    return f


PYM = {"Classical-EM": lambda X: em_gaussian(X), "Pairwise-Spearman": lambda X: pairwise_cellwise(X)[0],
       "MCD": lambda X: mcd(X)[0], "RU-v4a": lambda X: v4a(X)[0], "RU-FC": lambda X: fc(X)[0]}
RM = ["cellMCD_a0.5", "DI", "TSGS"]
CONDS = {"A0_mcar10": dict(eps=0.0), "A1_cellpos_g4_e05": dict(eps=0.05, kind="cellwise", gamma=4.0, sign="positive"),
         "A2_cellsym_g4_e10": dict(eps=0.10, kind="cellwise", gamma=4.0, sign="symmetric"),
         "A3_rowwise_g4_e05": dict(eps=0.05, kind="rowwise", gamma=4.0, sign="positive")}


def expA_rep(name, cond, r):
    path = f"{OUT}/A_{name}_{cond}_r{r}.pkl"
    if os.path.exists(path):
        return path
    Xs, y, cols, task = load(name)
    f = model(Xs, y, task)
    Xref = Xs[~np.isnan(Xs).any(1)]
    p = Xref.shape[1]
    rng0 = np.random.default_rng([RD_SEED, ["pima", "concrete", "german"].index(name)])
    Xe = Xref[rng0.choice(len(Xref), 12, replace=False)]
    Z = rng0.standard_normal((K_MC, p))
    ref = shap_mc(f, Xref.mean(0), np.cov(Xref, rowvar=False, bias=True), Xe, Z)
    c = CONDS[cond]
    a, b = np.random.SeedSequence([RD_SEED, ["pima", "concrete", "german"].index(name), list(CONDS).index(cond), r]).spawn(2)
    X = Xref.copy()
    if c["eps"] > 0:
        X, _, _ = contaminate(np.random.default_rng(a), X, np.median(X, 0), np.ones(p), c["eps"], c["kind"], c["gamma"], c["sign"], 0.5)
    X, _ = apply_missing(np.random.default_rng(b), X, 0.10)
    ests = {}
    for m, e in PYM.items():
        try:
            ests[m] = e(X)
        except Exception:
            ests[m] = None
    try:
        rr = run_r_batch({"x": X}, methods=RM)["x"]
        for m in RM:
            ests[m] = (rr[m]["mu"], rr[m]["Sigma"]) if rr[m]["ok"] else None
    except Exception:
        for m in RM:
            ests[m] = None
    rows = []
    for m, th in ests.items():
        if th is None:
            rows.append(dict(dataset=name, cond=cond, rep=r, method=m, fail=1)); continue
        try:
            ph = shap_mc(f, th[0], th[1], Xe, Z)
            assert np.all(np.isfinite(ph))
        except Exception:
            rows.append(dict(dataset=name, cond=cond, rep=r, method=m, fail=1)); continue
        rows.append(dict(dataset=name, cond=cond, rep=r, method=m, fail=0, rmse=float(np.sqrt(np.mean((ph - ref) ** 2))),
                         rel_rmse=float(np.sqrt(np.mean((ph - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))))
    pickle.dump(rows, open(path, "wb"))
    return path


def expB(name, B=40, n_sim=2000):
    path = f"{OUT}/B_{name}.pkl"
    if os.path.exists(path):
        return path
    Xs, y, cols, task = load(name)
    f = model(Xs, y, task)
    n, p = Xs.shape
    rng = np.random.default_rng([RD_SEED, 7, ["pima", "concrete", "german"].index(name)])
    comp = np.flatnonzero(~np.isnan(Xs).any(1))
    Xe = Xs[rng.choice(comp, 30, replace=False)]
    Z = rng.standard_normal((K_MC, p))
    th_c, th_v = em_gaussian(Xs), v4a(Xs)[0]
    ph_c, ph_v = shap_mc(f, *th_c, Xe, Z), shap_mc(f, *th_v, Xe, Z)
    boot_c, boot_v = [], []
    for b in range(B):
        idx = rng.integers(0, n, n)
        Xb = Xs[idx]
        boot_c.append(shap_mc(f, *em_gaussian(Xb), Xe, Z)); boot_v.append(shap_mc(f, *v4a(Xb)[0], Xe, Z))
    boot_c, boot_v = np.array(boot_c), np.array(boot_v)
    se_v = boot_v.std(0, ddof=1); se_cl = boot_c.std(0, ddof=1); se_d = (boot_c - boot_v).std(0, ddof=1)
    # truth-relative plug-in envelope at theta_v4a
    mu, S = th_v
    miss = np.isnan(Xs).mean()
    Xsim = mu + rng.standard_normal((n_sim, p)) @ np.linalg.cholesky(S).T
    M = rng.random(Xsim.shape) < miss
    Xm = Xsim.copy(); Xm[M] = np.nan
    phi_star = shap_mc(f, mu, S, Xe, Z)
    ph0 = shap_mc(f, *v4a(Xm)[0], Xe, Z); phc0 = shap_mc(f, *em_gaussian(Xm), Xe, Z)
    E0 = np.abs(ph0 - phi_star); b0 = ph0 - phc0
    env = {}
    cseed = int(rng.integers(1 << 31))
    for fam, cfgs in FAMILY.items():
        for e in (0.05, 0.10):
            best = E0.copy()
            for kind, t, sign in cfgs:
                Xc, _, _ = contaminate(np.random.default_rng(cseed), Xsim, mu, np.sqrt(np.diag(S)), e, kind, t, sign, 0.5)
                Xc[M] = np.nan
                best = np.maximum(best, np.abs(shap_mc(f, *v4a(Xc)[0], Xe, Z) - phi_star))
            env[f"B_{fam}_{e:.2f}"] = best
    out = dict(dataset=name, cols=cols, n=n, p=p, miss_rate=miss, Xe=Xe, phi_cl=ph_c, phi_v4a=ph_v, se_v4a=se_v,
               se_cl=se_cl, se_diff=se_d, b0=b0, E0=E0, env=env, n_sim=n_sim, B=B,
               flag_rate=None, theta_cl=th_c, theta_v4a=th_v)
    from ru_shap.two_stage import ru_v3_estimate
    from ru_shap.estimators import V4A
    _, info = ru_v3_estimate(Xs, return_info=True, **V4A)
    out["cell_flag_rate"] = float(info["cell_flags"][~np.isnan(Xs)].mean())
    out["row_flag_rate"] = float(info["row_flags"].mean())
    pickle.dump(out, open(path, "wb"))
    return path


if __name__ == "__main__":
    from ru_shap.experiment_utils import experiment_args, cap, keep
    args, cfg = experiment_args("realdata", __doc__.splitlines()[0], "realdata")
    OUT, RD_SEED = args.out, args.seed
    names = [nm for nm in ("pima", "concrete", "german") if keep(nm, args.only)]
    tasks = [(nm, c, r) for nm in names for c in CONDS for r in range(cap(cfg["reps"], args.reps))]
    Parallel(n_jobs=args.jobs, verbose=2)(delayed(expA_rep)(*t) for t in tasks)
    Parallel(n_jobs=args.jobs, verbose=2)(delayed(expB)(nm, B=cap(cfg["bootstrap"], args.reps)) for nm in names)
