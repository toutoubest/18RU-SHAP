"""Compare conditional SHAP estimators across contamination settings.

P1-P4: 200 replications; Q1-Q6: 50; Q7-Q8: 30.
Record attribution errors, ranking accuracy, fit failures and runtime.
"""

import os, pickle, time, traceback, sys
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import norm

from ru_shap.estimators import v4a, fc
from ru_shap.simulation import gen
from ru_shap.functions import make_function, PolyTrig
from ru_shap.conditional_shap import exact_shap_multi
from ru_shap.robust_utils import em_gaussian
from ru_shap.two_stage import ru_v3_estimate
from ru_shap.baselines import mcd, pairwise_cellwise
from ru_shap.r_bridge import run_r_batch
from ru_shap.data_generation import make_cov, sample_gaussian
from ru_shap.contamination import contaminate
from ru_shap.missingness import apply_missing

FINAL4_SEED = 71_717_171
PRIMARY = [("P1_cellsym_g4_e10_p8", dict(p=8, n=500, eps=0.10, kind="cellwise", gamma=4.0)),
           ("P2_rowwise_g3_e10_p6_n1000", dict(p=6, n=1000, eps=0.10, kind="rowwise", gamma=3.0, rho=0.6)),
           ("P3_mixed_g4_e10_p8_block_mar20", dict(p=8, n=500, eps=0.10, kind="mixed", gamma=4.0, dep="block", miss=0.2, mech="mar")),
           ("P4_clean_p8", dict(p=8, n=500, eps=0.0))]
SECONDARY = [("Q1_cellpos_g2.5_e10_p5", dict(p=5, n=500, eps=0.10, kind="cellwise", gamma=2.5, sign="positive")),
             ("Q2_cellsym_g8_e10_p10", dict(p=10, n=500, eps=0.10, kind="cellwise", gamma=8.0)),
             ("Q3_clustered_g3.5_e08_p9", dict(p=9, n=500, eps=0.08, kind="clustered", gamma=3.5)),
             ("Q4_t5_cellsym_g4_e10_p6", dict(p=6, n=500, eps=0.10, kind="cellwise", gamma=4.0, dist="t5")),
             ("Q5_t5_clean_p6", dict(p=6, n=500, eps=0.0, dist="t5")),
             ("Q6_cellsym_g4_e10_p12_n1000", dict(p=12, n=1000, eps=0.10, kind="cellwise", gamma=4.0)),
             ("Q7_ML_RF_cellpos_g3_p5", dict(p=5, n=500, eps=0.10, kind="cellwise", gamma=3.0, sign="positive", ml="RF")),
             ("Q8_ML_GBM_cellpos_g3_p5", dict(p=5, n=500, eps=0.10, kind="cellwise", gamma=3.0, sign="positive", ml="GBM"))]
OUT = "results/final_sim"

PY = {"Classical-EM": lambda X: em_gaussian(X), "Pairwise-Spearman": lambda X: pairwise_cellwise(X)[0],
      "MCD": lambda X: mcd(X)[0], "RU-v3": lambda X: ru_v3_estimate(X)[0], "RU-v4a": lambda X: v4a(X)[0],
      "RU-FC": lambda X: fc(X)[0]}
RM = ["cellMCD", "cellMCD_a0.5", "DI", "TSGS"]


def t_data(S, rep, seed, nu=5):
    """Multivariate t_nu clean data (scale Sigma), contamination/missingness as in gen()."""
    p, n = S["p"], S["n"]
    Sig = make_cov(p, S.get("rho", 0.5)); mu0 = np.zeros(p)
    def ts(r, m):
        Z = r.standard_normal((m, p)) @ np.linalg.cholesky(Sig).T
        return Z * np.sqrt(nu / r.chisquare(nu, m))[:, None]
    Xe = ts(np.random.default_rng([seed, 999]), S.get("n_eval", 10))
    a, b, c, d = np.random.SeedSequence([seed, rep]).spawn(4)
    X = ts(np.random.default_rng(a), n)
    X, _, _ = contaminate(np.random.default_rng(b), X, mu0, np.sqrt(nu / (nu - 2)) * np.ones(p), S.get("eps", 0.0), S.get("kind", "cellwise"), S.get("gamma", 3.0), "symmetric", 0.5)
    X, _ = apply_missing(np.random.default_rng(c), X, S.get("miss", 0.1))
    return X, Xe, mu0, Sig


def ml_model(kind, p, seed):
    from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
    from ru_shap.nongauss import m_true
    rng = np.random.default_rng([seed, 4242])
    S0 = make_cov(p, 0.5)
    Xtr = sample_gaussian(rng, 3000, np.zeros(p), S0)
    y = m_true(Xtr) + 0.5 * rng.standard_normal(3000)
    mdl = (RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=1, random_state=seed) if kind == "RF"
           else HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=seed)).fit(Xtr, y)
    return lambda X: mdl.predict(X)


def rep(i, nm, S, r, seed):
    path = f"{OUT}/{nm}_r{r}.pkl"
    if os.path.exists(path):
        return path
    S = dict(S, n_eval=S.get("n_eval", 10 if "ml" not in S else 8))
    p = S["p"]
    if S.get("dist") == "t5":
        from ru_shap.nongauss import t_oracle_value, shapley_from_value
        X, Xe, mu0, Sig = t_data(S, r, seed)
        b = np.zeros(p); b[:4] = [2, -1.5, 1, 0.5]
        f = PolyTrig(p, lin=b, quad={2: 0.5}, inter={(1, 3): 0.7})
        truth = {"poly": shapley_from_value(t_oracle_value(f, mu0, Sig, 5, Xe), p, Xe.shape[0])}
        shap_of = lambda mu, Sg: {"poly": exact_shap_multi({"poly": f}, mu, Sg, Xe)["poly"]}
    elif "ml" in S:
        from ru_shap.nongauss import gauss_mc_value, shapley_from_value
        X, Xe, mu0, S0, *_ = gen(S, r, seed)
        f = ml_model(S["ml"], p, seed)
        Zstd = np.random.default_rng([seed, 77]).standard_normal((500, p))
        truth = {"ml": shapley_from_value(gauss_mc_value(f, mu0, S0, Xe, Zstd), p, Xe.shape[0])}
        shap_of = lambda mu, Sg: {"ml": shapley_from_value(gauss_mc_value(f, mu, Sg, Xe, Zstd), p, Xe.shape[0])}
    else:
        X, Xe, mu0, S0, *_ = gen(S, r, seed)
        fs = {k: make_function(k, p) for k in ["linear", "nonlinear", "interaction"]}
        truth = exact_shap_multi(fs, mu0, S0, Xe)
        shap_of = lambda mu, Sg: exact_shap_multi(fs, mu, Sg, Xe)
    rows = []
    ests = {}
    for m, est in PY.items():
        t0 = time.perf_counter()
        try:
            ests[m] = (est(X), time.perf_counter() - t0)
        except Exception:
            ests[m] = (None, time.perf_counter() - t0)
    try:
        rr = run_r_batch({"x": X}, methods=RM)["x"]
    except Exception:
        traceback.print_exc(); rr = {m: dict(ok=False, time=np.nan) for m in RM}
    for m in RM:
        ests[m] = (((rr[m]["mu"], rr[m]["Sigma"]) if rr[m]["ok"] else None), rr[m]["time"])
    for m, (th, tt) in ests.items():
        rec = dict(scenario=nm, rep=r, method=m, time=tt, fail=int(th is None))
        if th is not None:
            try:
                ph = shap_of(*th)
                # Compare attribution sums with the prediction minus its baseline.
                errs = {k: ph[k] - truth[k] for k in truth}
                rec.update(rmse=float(np.mean([np.sqrt(np.mean(e ** 2)) for e in errs.values()])),
                           mae=float(np.mean([np.mean(np.abs(e)) for e in errs.values()])),
                           sigma_err=float(np.linalg.norm(th[1] - (Sig if S.get("dist") == "t5" else S0) * (5 / 3 if S.get("dist") == "t5" else 1))),
                           sign=float(np.mean([np.mean(np.sign(ph[k]) == np.sign(truth[k])) for k in truth])),
                           rank=float(np.mean([np.mean([np.corrcoef(np.argsort(np.argsort(-np.abs(a))), np.argsort(np.argsort(-np.abs(b_))))[0, 1]
                                                       for a, b_ in zip(ph[k], truth[k])]) for k in truth])))
            except Exception:
                rec["fail"] = 1
        rows.append(rec)
    pickle.dump(rows, open(path, "wb"))
    return path


if __name__ == "__main__":
    import sys
    which = sys.argv.pop(1) if len(sys.argv) > 1 and sys.argv[1] in ("all", "primary", "secondary") else "all"
    from ru_shap.experiment_utils import experiment_args, cap, keep
    args, cfg = experiment_args("final_sim", __doc__.splitlines()[0], "final_sim")
    OUT, FINAL4_SEED = args.out, args.seed
    tasks = []
    if which in ("all", "primary"):
        tasks += [(i, nm, S, r, FINAL4_SEED + i) for i, (nm, S) in enumerate(PRIMARY) if keep(nm, args.only)
                  for r in range(cap(cfg["reps_primary"], args.reps))]
    if which in ("all", "secondary"):
        tasks += [(i, nm, S, r, FINAL4_SEED + 100 + i) for i, (nm, S) in enumerate(SECONDARY) if keep(nm, args.only)
                  for r in range(cap(cfg["reps_ml"] if "ml" in S else cfg["reps_secondary"], args.reps))]
    Parallel(n_jobs=args.jobs, verbose=2)(delayed(rep)(*t) for t in tasks)
