"""Collect per-replication outputs for the tables and figures."""
import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd
from scipy.stats import norm

from ru_shap.experiment_utils import repo_root
from ru_shap.inference import cv_bias_aware

Z = norm.ppf(0.975)


def matched(kind, eps):
    """Envelope families and levels matching the true contamination of an interval-validation setting."""
    if eps == 0 or kind == "none":
        return {}
    return {"cellwise": {"cell": eps}, "rowwise": {"row": eps}, "mixed": {"cell": eps / 2, "row": eps / 2},
            "clustered": {"cell": eps, "row": eps}}[kind]


def env_at(d, fam, e):
    """Envelope at eps_bar = e (linear interpolation between the computed levels; e = 0 gives E0)."""
    lv = [0.0, 0.05, 0.10, 0.20]
    cols = [None, f"B_{fam}_0.05", f"B_{fam}_0.10", f"B_{fam}_0.20"]
    if e <= 0:
        return d.E0
    for j in range(1, 4):
        if e <= lv[j] + 1e-12:
            lo = d.E0 if j == 1 else d[cols[j - 1]]
            w = (e - lv[j - 1]) / (lv[j] - lv[j - 1])
            return (1 - w) * lo + w * d[cols[j]]
    return d[cols[3]] * e / 0.20


def interval_table(res):
    rows = []
    for f in glob.glob(os.path.join(res, "interval_val", "*.pkl")):
        r = pickle.load(open(f, "rb"))
        for k, v in r["recs"].items():
            d = pd.DataFrame(v); d["func"] = k; d["setting"] = r["setting"]; d["rep"] = r["rep"]; d["n"] = r["n"]
            d["eps"] = r["eps"]; d["kind"] = r["kind"]; d["t_env"] = r["t_env"]; d["t_an"] = r["t_an"]
            rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d["kind"] = d["kind"].fillna("none")
    key = ["setting", "func", "point", "feature"]
    d["sd_mc"] = d.groupby(key).est.transform("std")
    d["bias_mc"] = d.groupby(key).est.transform("mean") - d.truth
    I = {"V4a variance-only (two-step)": Z * d.se}
    for e in (0.05, 0.10, 0.20):
        Bu = env_at(d, "cell", e) + env_at(d, "row", e) - d.E0
        I[f"SI union eps_bar={e:.2f}"] = cv_bias_aware(Bu / d.se) * d.se
        I[f"SI cell-only eps_bar={e:.2f}"] = cv_bias_aware(env_at(d, "cell", e) / d.se) * d.se
        I[f"SI row-only eps_bar={e:.2f}"] = cv_bias_aware(env_at(d, "row", e) / d.se) * d.se
    I["SI union eps_bar=0.10 additive"] = Z * d.se + (env_at(d, "cell", .10) + env_at(d, "row", .10) - d.E0)
    mk = pd.Series(0.0, index=d.index)
    for (kind, eps), idx in d.groupby(["kind", "eps"]).groups.items():
        mm = matched(kind, eps)
        sub = d.loc[idx]
        mk.loc[idx] = sub.E0.copy() if not mm else sum(env_at(sub, f, e) for f, e in mm.items()) - (len(mm) - 1) * sub.E0
    I["SI known eps, matched family"] = cv_bias_aware(mk / d.se) * d.se
    I["SI eps_bar=0 (clean-model bias only)"] = cv_bias_aware(d.E0 / d.se) * d.se
    I["Oracle bias-aware"] = cv_bias_aware(np.abs(d.bias_mc) / d.sd_mc) * d.sd_mc
    I["Classical ML sandwich"] = Z * d.se_cl
    for nm, h in I.items():
        c = d.est if nm != "Classical ML sandwich" else d.est_cl
        d[f"cov|{nm}"] = (np.abs(d.truth - c) <= h).astype(float)
        d[f"wid|{nm}"] = 2 * h
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=os.path.join(repo_root(), "results"))
    res = ap.parse_args().results
    if glob.glob(os.path.join(res, "final_sim", "*.pkl")):
        pd.DataFrame(sum([pickle.load(open(f, "rb")) for f in glob.glob(os.path.join(res, "final_sim", "*.pkl"))], [])) \
            .to_csv(os.path.join(res, "final_sim_raw.csv"), index=False)
    if glob.glob(os.path.join(res, "ablation_sens", "*.pkl")):
        pd.DataFrame(sum([pickle.load(open(f, "rb")) for f in glob.glob(os.path.join(res, "ablation_sens", "*.pkl"))], [])) \
            .to_csv(os.path.join(res, "ablation_sens_raw.csv"), index=False)
    if glob.glob(os.path.join(res, "realdata", "A_*.pkl")):
        pd.DataFrame(sum([pickle.load(open(f, "rb")) for f in glob.glob(os.path.join(res, "realdata", "A_*.pkl"))], [])) \
            .to_csv(os.path.join(res, "realdata_A_raw.csv"), index=False)
    if glob.glob(os.path.join(res, "interval_val", "*.pkl")):
        interval_table(res).to_csv(os.path.join(res, "interval_val_attr_level.csv.gz"), index=False, compression="gzip")
    print("collected into", res)


if __name__ == "__main__":
    main()
