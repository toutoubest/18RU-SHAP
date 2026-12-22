"""Red Wine Quality experiment.

Experiment A uses eight replications per condition and 12 explained observations.
Experiment B uses 40 bootstrap resamples and 15 explained observations.
Conditional SHAP uses 100 Monte Carlo draws.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import pickle
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
import realdata as R
from ru_shap.estimators import v4a
from ru_shap.conditional_shap import shap_mc
from ru_shap.envelope import FAMILY
from ru_shap.robust_utils import em_gaussian
from ru_shap.contamination import contaminate
from ru_shap.missingness import apply_missing
from ru_shap.r_bridge import run_r_batch

WINE_SEED = 12_121_212
OUT = "results/wine"
COLS = ["fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar", "chlorides", "free_SO2",
        "total_SO2", "density", "pH", "sulphates", "alcohol"]


def load():
    d = pd.read_csv(os.path.join(R.DATA, "winequality-red.csv"), header=None)
    X = d.iloc[:, :11].astype(float).values; y = d.iloc[:, 11].values.astype(float)
    for j in (3, 4, 5, 6, 9):
        X[:, j] = np.log(X[:, j])
    med = np.median(X, 0); mad = 1.4826 * np.median(np.abs(X - med), 0)
    return (X - med) / mad, y


def model(Xs, y):
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(Xs, y)
    return lambda X: m.predict(X)


def expA(cond, r):
    path = f"{OUT}/A_wine_{cond}_r{r}.pkl"
    if os.path.exists(path):
        return path
    Xs, y = load(); f = model(Xs, y); p = 11
    rng0 = np.random.default_rng([WINE_SEED, 0])
    Xe = Xs[rng0.choice(len(Xs), 12, replace=False)]; Z = rng0.standard_normal((100, p))
    ref = shap_mc(f, Xs.mean(0), np.cov(Xs, rowvar=False, bias=True), Xe, Z)
    c = R.CONDS[cond]
    a, b = np.random.SeedSequence([WINE_SEED, list(R.CONDS).index(cond), r]).spawn(2)
    X = Xs.copy()
    if c["eps"] > 0:
        X, _, _ = contaminate(np.random.default_rng(a), X, np.median(X, 0), np.ones(p), c["eps"], c["kind"], c["gamma"], c["sign"], 0.5)
    X, _ = apply_missing(np.random.default_rng(b), X, 0.10)
    ests = {}
    for m, e in R.PYM.items():
        try: ests[m] = e(X)
        except Exception: ests[m] = None
    try:
        rr = run_r_batch({"x": X}, methods=R.RM)["x"]
        for m in R.RM: ests[m] = (rr[m]["mu"], rr[m]["Sigma"]) if rr[m]["ok"] else None
    except Exception:
        for m in R.RM: ests[m] = None
    rows = []
    for m, th in ests.items():
        try:
            assert th is not None
            ph = shap_mc(f, th[0], th[1], Xe, Z); assert np.all(np.isfinite(ph))
            rows.append(dict(dataset="wine", cond=cond, rep=r, method=m, fail=0, rmse=float(np.sqrt(np.mean((ph - ref) ** 2))),
                             rel_rmse=float(np.sqrt(np.mean((ph - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))))
        except Exception:
            rows.append(dict(dataset="wine", cond=cond, rep=r, method=m, fail=1))
    pickle.dump(rows, open(path, "wb")); return path


def expB(B=40, n_sim=2000):
    path = f"{OUT}/B_wine.pkl"
    if os.path.exists(path):
        return path
    Xs, y = load(); f = model(Xs, y); n, p = Xs.shape
    rng = np.random.default_rng([WINE_SEED, 7])
    Xe = Xs[rng.choice(n, 15, replace=False)]; Z = rng.standard_normal((100, p))
    th_c, th_v = em_gaussian(Xs), v4a(Xs)[0]
    ph_c, ph_v = shap_mc(f, *th_c, Xe, Z), shap_mc(f, *th_v, Xe, Z)
    bc, bv = [], []
    for _ in range(B):
        Xb = Xs[rng.integers(0, n, n)]
        bc.append(shap_mc(f, *em_gaussian(Xb), Xe, Z)); bv.append(shap_mc(f, *v4a(Xb)[0], Xe, Z))
    bc, bv = np.array(bc), np.array(bv)
    mu, S = th_v
    Xsim = mu + rng.standard_normal((n_sim, p)) @ np.linalg.cholesky(S).T
    phi_star = shap_mc(f, mu, S, Xe, Z)
    ph0 = shap_mc(f, *v4a(Xsim)[0], Xe, Z); phc0 = shap_mc(f, *em_gaussian(Xsim), Xe, Z)
    E0 = np.abs(ph0 - phi_star); env = {}
    cseed = int(rng.integers(1 << 31))
    for fam, cfgs in FAMILY.items():
        for e in (0.05, 0.10):
            best = E0.copy()
            for kind, t, sign in cfgs:
                Xc, _, _ = contaminate(np.random.default_rng(cseed), Xsim, mu, np.sqrt(np.diag(S)), e, kind, t, sign, 0.5)
                best = np.maximum(best, np.abs(shap_mc(f, *v4a(Xc)[0], Xe, Z) - phi_star))
            env[f"B_{fam}_{e:.2f}"] = best
    from ru_shap.two_stage import ru_v3_estimate
    from ru_shap.estimators import V4A
    _, info = ru_v3_estimate(Xs, return_info=True, **V4A)
    out = dict(dataset="wine", cols=COLS, n=n, p=p, miss_rate=0.0, Xe=Xe, phi_cl=ph_c, phi_v4a=ph_v,
               se_v4a=bv.std(0, ddof=1), se_cl=bc.std(0, ddof=1), se_diff=(bc - bv).std(0, ddof=1), b0=ph0 - phc0, E0=E0,
               env=env, n_sim=n_sim, B=B, cell_flag_rate=float(info["cell_flags"].mean()), row_flag_rate=float(info["row_flags"].mean()))
    pickle.dump(out, open(path, "wb")); return path


if __name__ == "__main__":
    from ru_shap.experiment_utils import experiment_args, cap
    args, cfg = experiment_args("wine", __doc__.splitlines()[0], "wine")
    OUT, WINE_SEED = args.out, args.seed
    Parallel(n_jobs=args.jobs, verbose=2)(delayed(expA)(c, r) for c in R.CONDS for r in range(cap(cfg["reps"], args.reps)))
    expB(B=cap(cfg["bootstrap"], args.reps))
