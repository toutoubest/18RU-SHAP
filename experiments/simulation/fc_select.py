"""Compare RU-SHAP-C configurations with RU-SHAP.

A candidate qualifies if its mean and worst contaminated-scenario log-RMSE
ratios are at most 0.05 and 0.10, respectively. Among qualifying candidates,
select the one with the smallest clean variance bias; otherwise retain RU-SHAP.
"""

import numpy as np, pandas as pd, sys
from joblib import Parallel, delayed
from scipy.stats import norm
from ru_shap.data_generation import make_cov, sample_gaussian
from ru_shap.contamination import contaminate
from ru_shap.missingness import apply_missing
from ru_shap.functions import make_function
from ru_shap.conditional_shap import exact_shap_multi
from ru_shap.two_stage import ru_v3_estimate
from ru_shap.fc import ru_fc_estimate

V4A = dict(row_a=float(norm.ppf(0.975)), row_b=float(norm.ppf(0.99)))
CANDS = {"v4a": lambda X: ru_v3_estimate(X, **V4A)[0],
         "FC(.05,.01)": lambda X: ru_fc_estimate(X, alpha1=0.05, alpha2=0.01)[0],
         "FC(.01,.001)": lambda X: ru_fc_estimate(X, alpha1=0.01, alpha2=0.001)[0],
         "FC(.05,.001)": lambda X: ru_fc_estimate(X, alpha1=0.05, alpha2=0.001)[0]}
SEED = 40_404_040
SCEN = [("clean_p6_n1000", dict(p=6, n=1000, eps=0.0)),
        ("cell_sym_g3_p8", dict(p=8, kind="cellwise", gamma=3.0)),
        ("cell_pos_g2.5_p5", dict(p=5, kind="cellwise", gamma=2.5, sign="positive")),
        ("rowwise_g3_p6_n1000", dict(p=6, n=1000, kind="rowwise", gamma=3.0, rho=0.6)),
        ("mixed_g4_p8", dict(p=8, kind="mixed", gamma=4.0)),
        ("clustered_g3_p8_e08", dict(p=8, kind="clustered", gamma=3.0, eps=0.08))]
BASE = dict(n=500, rho=0.5, eps=0.10, kind="cellwise", gamma=3.0, sign="symmetric", miss=0.1)


def rep(i, ov, r):
    S = dict(BASE, **ov); p, n = S["p"], S["n"]
    mu0, S0 = np.zeros(p), make_cov(p, S["rho"])
    a, b, c, d = np.random.SeedSequence([SEED, i, r]).spawn(4)
    Xe = sample_gaussian(np.random.default_rng(d), 15, mu0, S0)
    fs = {k: make_function(k, p) for k in ["linear", "nonlinear", "interaction"]}
    tr = exact_shap_multi(fs, mu0, S0, Xe)
    X = sample_gaussian(np.random.default_rng(a), n, mu0, S0)
    X, _, _ = contaminate(np.random.default_rng(b), X, mu0, np.ones(p), S["eps"], S["kind"], S["gamma"], S["sign"], 0.5)
    X, _ = apply_missing(np.random.default_rng(c), X, S["miss"])
    out = []
    for m, f in CANDS.items():
        mu, Sg = f(X)
        ph = exact_shap_multi(fs, mu, Sg, Xe)
        out.append(dict(scenario=SCEN[i][0], rep=r, method=m, rmse=np.mean([np.sqrt(np.mean((ph[k] - tr[k]) ** 2)) for k in fs])))
    return out


def popbias(r, miss):
    p = 6; S0 = make_cov(p, 0.5)
    X = sample_gaussian(np.random.default_rng([SEED, 99, r]), 6000, np.zeros(p), S0)
    if miss: X, _ = apply_missing(np.random.default_rng([SEED, 98, r]), X, miss)
    return [dict(method=m, rep=r, miss=miss, var_relbias=np.mean(np.diag(f(X)[1]) - 1)) for m, f in CANDS.items()]


if __name__ == "__main__":
    import os
    from ru_shap.experiment_utils import experiment_args, cap, keep
    args, cfg = experiment_args("fc_select", __doc__.splitlines()[0], "")
    SEED = args.seed
    res = Parallel(n_jobs=args.jobs, verbose=1)(delayed(rep)(i, ov, r) for i, (nm, ov) in enumerate(SCEN) if keep(nm, args.only)
                                               for r in range(cap(cfg["reps"], args.reps)))
    df = pd.DataFrame(sum(res, [])); df.to_csv(os.path.join(args.out, "fc_select_dev.csv"), index=False)
    pb = pd.DataFrame(sum(Parallel(n_jobs=args.jobs)(delayed(popbias)(r, m) for r in range(cap(cfg["popbias_reps"], args.reps))
                                                      for m in (0.0, 0.2)), []))
    pb.to_csv(os.path.join(args.out, "fc_select_popbias.csv"), index=False)
    pd.set_option("display.width", 200)
    L = np.log(df.pivot_table(index=["scenario", "rep"], columns="method", values="rmse"))
    rel = L.sub(L["v4a"], axis=0).groupby(level=0).mean()
    print(rel.round(3))
    cont = rel.drop(index="clean_p6_n1000", errors="ignore")
    print("mean contaminated", cont.mean().round(3).to_dict(), "worst", cont.max().round(3).to_dict())
    print(pb.groupby(["miss", "method"]).var_relbias.mean().round(4).unstack(0))
