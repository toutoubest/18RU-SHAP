"""Component ablation and one-at-a-time tuning sensitivity (30 replications per setting)."""

import os, pickle, sys
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import norm
from ru_shap.estimators import v4a
from ru_shap.simulation import gen
from ru_shap.functions import make_function
from ru_shap.conditional_shap import exact_shap_multi
from ru_shap.two_stage import trimmed_start, V3Config

ABL_SEED = 81_818_181
SCEN = [("A_cellsym_g4_p8", dict(p=8, n=500, eps=0.10, kind="cellwise", gamma=4.0)),
        ("A_rowwise_g3_p6_n1000", dict(p=6, n=1000, eps=0.10, kind="rowwise", gamma=3.0, rho=0.6)),
        ("A_mixed_g4_p8", dict(p=8, n=500, eps=0.10, kind="mixed", gamma=4.0)),
        ("A_clean_p8", dict(p=8, n=500, eps=0.0)),
        ("A_cellpos_g2.5_p5", dict(p=5, n=500, eps=0.10, kind="cellwise", gamma=2.5, sign="positive"))]
Z = norm.ppf
VARIANTS = {
    # ablation
    "full v4a": {},
    "-robust init (pairwise start, no C-steps)": dict(start="pairwise"),
    "-cellwise robustification": dict(cell_weight="hard", alpha_cell=1e-12),
    "-rowwise weights (Stage 2)": dict(row_weights=False),
    "-row trimming in Stage 1 (h=1)": dict(h_frac=1.0),
    "-consistency correction": dict(consistency=False),
    "Stage 1 only (no reweighting)": "STAGE1",
    # sensitivity (one at a time)
    "cell taper start a=1.645": dict(soft_a=float(Z(0.95))),
    "cell taper start a=2.326": dict(soft_a=float(Z(0.99))),
    "cell taper end alpha=0.001": dict(alpha_soft_end=0.001),
    "cell taper end alpha=0.05": dict(alpha_soft_end=0.05),
    "row taper (1.645,1.96)": dict(row_a=float(Z(0.95)), row_b=float(Z(0.975))),
    "row taper (2.326,3.09) [=v3]": dict(row_a=float(Z(0.99)), row_b=float(Z(0.999))),
    "h=0.60": dict(h_frac=0.60),
    "h=0.90": dict(h_frac=0.90),
    "ridge=1e-3": dict(ridge=1e-3),
    "ridge=1e-2": dict(ridge=1e-2),
}
OUT = "results/ablation_sens"


def rep(i, nm, S, r):
    path = f"{OUT}/{nm}_r{r}.pkl"
    if os.path.exists(path):
        return path
    S = dict(S, n_eval=10); p = S["p"]
    X, Xe, mu0, S0, *_ = gen(S, r, ABL_SEED + i)
    fs = {k: make_function(k, p) for k in ["linear", "nonlinear", "interaction"]}
    tr = exact_shap_multi(fs, mu0, S0, Xe)
    rows = []
    for vn, kw in VARIANTS.items():
        try:
            if kw == "STAGE1":
                from ru_shap.estimators import V4A
                mu, Sg, _ = trimmed_start(X, 0.75, cfg=V3Config(**V4A))
            else:
                mu, Sg = v4a(X, **kw)[0]
            ph = exact_shap_multi(fs, mu, Sg, Xe)
            rows.append(dict(scenario=nm, rep=r, variant=vn, fail=0,
                             rmse=float(np.mean([np.sqrt(np.mean((ph[k] - tr[k]) ** 2)) for k in fs])),
                             var_bias=float(np.mean(np.diag(Sg) - np.diag(S0)))))
        except Exception:
            rows.append(dict(scenario=nm, rep=r, variant=vn, fail=1))
    pickle.dump(rows, open(path, "wb"))
    return path


if __name__ == "__main__":
    from ru_shap.experiment_utils import experiment_args, cap, keep
    args, cfg = experiment_args("ablation_sens", __doc__.splitlines()[0], "ablation_sens")
    OUT, ABL_SEED = args.out, args.seed
    tasks = [(i, nm, S, r) for i, (nm, S) in enumerate(SCEN) if keep(nm, args.only) for r in range(cap(cfg["reps"], args.reps))]
    Parallel(n_jobs=args.jobs, verbose=2)(delayed(rep)(*t) for t in tasks)
