"""Evaluate bias, RMSE, sandwich standard errors and coverage under clean Gaussian data."""

import os, sys, pickle, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from ru_shap.estimators import v4a, fc, V4A
from ru_shap.simulation import gen
from ru_shap.functions import make_function
from ru_shap.conditional_shap import exact_shap_multi
from ru_shap.robust_utils import em_gaussian
from ru_shap.inference import FrozenFit, twostep_cov, sandwich_cov, jacobian, shap_vector, pack

CLEAN_SEED = 51_515_151
# 100 replications for n <= 2000; 40 for n = 5000 and the structure grid.
SET = [(f"n{n}_ar0.5_mcar10", dict(n=n, rho=0.5, dep="ar1", miss=0.1, mech="mcar"), 100 if n <= 2000 else 40) for n in (250, 500, 1000, 2000, 5000)]
SET += [(f"n1000_{dep}{rho}_{lab}", dict(n=1000, rho=rho, dep=dep, miss=m, mech=mech), 60)
        for dep, rho in (("ar1", 0.3), ("ar1", 0.7), ("block", 0.5))
        for lab, m, mech in (("complete", 0.0, "mcar"), ("mcar20", 0.2, "mcar"), ("mar20", 0.2, "mar"))]
SET = [(a, b, 40 if a.startswith("n1000_") and "_ar0.5_" not in a else c) for a, b, c in SET]
FUNCS = ["linear", "nonlinear"]
OUT = "results/clean_eval"


def rep(i, nm, S, r):
    path = f"{OUT}/{nm}_r{r}.pkl"
    if os.path.exists(path):
        return path
    S = dict(S, p=5, eps=0.0, n_eval=10)
    X, Xe, mu0, S0, *_ = gen(S, r, CLEAN_SEED + i)
    fs = {k: make_function(k, 5) for k in FUNCS}
    tr = {k: v.ravel() for k, v in exact_shap_multi(fs, mu0, S0, Xe).items()}
    rec = dict(setting=nm, rep=r)
    t0 = time.perf_counter()
    fv = FrozenFit(X, "v3", cfg_overrides=V4A)
    Vv = twostep_cov(fv); Jv = jacobian(fv.theta, fs, Xe, 5)
    t_v = time.perf_counter() - t0
    fcl = FrozenFit(X, "classical"); Vc = sandwich_cov(fcl); Jc = jacobian(fcl.theta, fs, Xe, 5)
    (mf, Sf), = fc(X)
    res = {}
    for lab, th, J, V in (("v4a", fv.theta, Jv, Vv), ("classical", fcl.theta, Jc, Vc), ("FC", pack(mf, Sf), None, None)):
        ph = shap_vector(th, fs, Xe, 5)
        res[lab] = dict(theta=th, phi={k: ph[k] for k in fs},
                        se=None if J is None else {k: np.sqrt(np.einsum("ad,de,ae->a", J[k], V, J[k])) for k in fs})
    rec.update(truth=tr, theta0=pack(mu0, S0), res=res, t_v4a=t_v)
    pickle.dump(rec, open(path, "wb"))
    return path


if __name__ == "__main__":
    from ru_shap.experiment_utils import experiment_args, cap, keep
    args, _ = experiment_args("clean_eval", __doc__.splitlines()[0], "clean_eval")
    OUT, CLEAN_SEED = args.out, args.seed
    tasks = [(i, nm, S, r) for i, (nm, S, R) in enumerate(SET) if keep(nm, args.only) for r in range(cap(R, args.reps))]
    Parallel(n_jobs=args.jobs, verbose=2)(delayed(rep)(*t) for t in tasks)
