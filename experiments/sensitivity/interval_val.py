"""Evaluate sensitivity intervals and the attribution reliability diagnostic using simulated data."""

import os, pickle, time
import numpy as np
from joblib import Parallel, delayed
from ru_shap.estimators import V4A, v4a
from ru_shap.simulation import gen
from ru_shap.envelope import bias_envelope
from ru_shap.functions import make_function
from ru_shap.conditional_shap import exact_shap_multi
from ru_shap.inference import FrozenFit, twostep_cov, sandwich_cov, joint_cov_twostep, jacobian, shap_vector

INT_SEED = 61_616_161
SET = [("I1_clean_n500", dict(n=500, eps=0.0)),
       ("I2_cellpos_g3_e05_n1000", dict(n=1000, eps=0.05, kind="cellwise", gamma=3.0, sign="positive")),
       ("I3_cellsym_g4_e10_n500_block", dict(n=500, eps=0.10, kind="cellwise", gamma=4.0, dep="block")),
       ("I4_rowwise_g3_e10_n500", dict(n=500, eps=0.10, kind="rowwise", gamma=3.0, sign="positive")),
       ("I5_mixed_g4_e10_n1000_mar20", dict(n=1000, eps=0.10, kind="mixed", gamma=4.0, sign="positive", miss=0.2, mech="mar")),
       ("I6_clustered_g4_e08_n500", dict(n=500, eps=0.08, kind="clustered", gamma=4.0, sign="positive"))]
REPS = 25
FUNCS = ["linear", "nonlinear"]
OUT = "results/interval_val"


def rep(i, nm, S, r):
    path = f"{OUT}/{nm}_r{r}.pkl"
    if os.path.exists(path):
        return path
    S = dict(S, p=5, n_eval=10)
    X, Xe, mu0, S0, cm, rm, d = gen(S, r, INT_SEED + i)
    fs = {k: make_function(k, 5) for k in FUNCS}
    tr = {k: v.ravel() for k, v in exact_shap_multi(fs, mu0, S0, Xe).items()}
    t0 = time.perf_counter()
    fv = FrozenFit(X, "v3", cfg_overrides=V4A)
    fcl = FrozenFit(X, "classical")
    Vv, Vc, Vj = twostep_cov(fv), sandwich_cov(fcl), joint_cov_twostep(fcl, fv)
    Jv, Jc = jacobian(fv.theta, fs, Xe, 5), jacobian(fcl.theta, fs, Xe, 5)
    ev, ec = shap_vector(fv.theta, fs, Xe, 5), shap_vector(fcl.theta, fs, Xe, 5)
    t_an = time.perf_counter() - t0
    t1 = time.perf_counter()
    env = bias_envelope(fv.theta, 5, 1 - fv.obs.mean(), fs, Xe, est=v4a, seed=int(d.generate_state(1)[0]))
    t_env = time.perf_counter() - t1
    recs = {}
    for k in FUNCS:
        L = np.hstack([Jc[k], -Jv[k]])
        recs[k] = dict(truth=tr[k], est=ev[k], est_cl=ec[k],
                       se=np.sqrt(np.einsum("ad,de,ae->a", Jv[k], Vv, Jv[k])),
                       se_cl=np.sqrt(np.einsum("ad,de,ae->a", Jc[k], Vc, Jc[k])),
                       se_diff=np.sqrt(np.maximum(np.einsum("ad,de,ae->a", L, Vj, L), 1e-16)), **env[k],
                       feature=np.tile(np.arange(5), 10), point=np.repeat(np.arange(10), 5))
    pickle.dump(dict(setting=nm, rep=r, n=S["n"], eps=S["eps"], kind=S.get("kind"), recs=recs, t_an=t_an, t_env=t_env),
                open(path, "wb"))
    return path


if __name__ == "__main__":
    from ru_shap.experiment_utils import experiment_args, cap, keep
    args, cfg = experiment_args("interval_val", __doc__.splitlines()[0], "interval_val")
    OUT, INT_SEED = args.out, args.seed
    tasks = [(i, nm, S, r) for i, (nm, S) in enumerate(SET) if keep(nm, args.only) for r in range(cap(cfg["reps"], args.reps))]
    Parallel(n_jobs=args.jobs, verbose=2)(delayed(rep)(*t) for t in tasks)
