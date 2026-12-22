"""Separate the row and cell corrections in RU-SHAP-C with Stage 1 initialized at the true moments."""
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ru_shap.data_generation import make_cov, sample_gaussian
from ru_shap.missingness import apply_missing
from ru_shap.fc import ru_fc_estimate

V = {"rows only": dict(cell_rule=False), "cells only": dict(row_weights=False), "both": {},
     "both, alpha2=0.001": dict(alpha2=0.001)}
SEED_DATA, SEED_MISS = 93, 94


def one(rep, miss):
    p = 6; S = make_cov(p, 0.5)
    X = sample_gaussian(np.random.default_rng([SEED_DATA, rep]), 6000, np.zeros(p), S)
    if miss: X, _ = apply_missing(np.random.default_rng([SEED_MISS, rep]), X, miss)
    out = []
    for nm, kw in V.items():
        (m, Sh), = ru_fc_estimate(X, init=(np.zeros(p), S), **kw)
        out.append(dict(variant=nm, miss=miss, rep=rep, var_relbias=np.mean(np.diag(Sh) - 1)))
    return out


if __name__ == "__main__":
    from ru_shap.experiment_utils import experiment_args, cap
    args, cfg = experiment_args("fc_components", __doc__.splitlines()[0], "")
    SEED_DATA, SEED_MISS = cfg["seed_data"], cfg["seed_missing"]
    df = pd.DataFrame(sum(Parallel(n_jobs=args.jobs)(delayed(one)(r, m) for r in range(cap(cfg["reps"], args.reps))
                                                     for m in (0.0, 0.2)), []))
    print(df.groupby(["miss", "variant"]).var_relbias.agg(["mean", "sem"]).round(4))
    df.to_csv(os.path.join(args.out, "fc_components.csv"), index=False)
