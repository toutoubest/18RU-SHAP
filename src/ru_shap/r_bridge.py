"""Call cellMCD, DI and TSGS through Rscript.

Set RU_SHAP_R_SCRIPT to override the default path to baselines/r_baselines.R.
"""
import os, subprocess, tempfile, shutil
import numpy as np

R_SCRIPT = os.environ.get("RU_SHAP_R_SCRIPT", os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "baselines", "r_baselines.R")))
R_METHODS = ["cellMCD", "cellMCD_a0.5", "DI", "TSGS"]


def write_inputs(datasets, in_dir):
    os.makedirs(in_dir, exist_ok=True)
    for key, X in datasets.items():
        np.savetxt(os.path.join(in_dir, f"{key}.csv"), X, delimiter=",", fmt="%.10g")
    # numpy writes nan as 'nan' -> convert to NA
    for key in datasets:
        fp = os.path.join(in_dir, f"{key}.csv")
        with open(fp) as fh:
            s = fh.read().replace("nan", "NA")
        with open(fp, "w") as fh:
            fh.write(s)


def read_outputs(out_dir, key, n, p, methods=None):
    res = {}
    for m in (methods or R_METHODS):
        with open(os.path.join(out_dir, f"{key}__{m}.csv")) as fh:
            v = np.array([np.nan if s.strip() == "NA" else float(s) for s in fh.read().split()])
        ok, t = int(v[0]), float(v[1])
        if not ok:
            res[m] = dict(ok=False, time=t)
            continue
        mu = v[2:2 + p]
        S = v[2 + p:2 + p + p * p].reshape(p, p, order="F")
        fl = v[2 + p + p * p:]
        flags = None if np.all(np.isnan(fl)) else fl.reshape(n, p, order="F").astype(bool)
        res[m] = dict(ok=True, time=t, mu=mu, Sigma=(S + S.T) / 2, flags=flags)
    return res


def run_r_batch(datasets, methods=None):
    """datasets: dict key -> (n,p) array with NaN. Returns dict key -> {method: result}."""
    if not os.path.exists(R_SCRIPT):
        raise FileNotFoundError(f"R script not found at {R_SCRIPT}; install the package in editable mode from the "
                                "repository or set RU_SHAP_R_SCRIPT")
    tmp = tempfile.mkdtemp(prefix="rbase_")
    try:
        write_inputs(datasets, os.path.join(tmp, "in"))
        cmd = ["Rscript", R_SCRIPT, os.path.join(tmp, "in"), os.path.join(tmp, "out")]
        if methods:
            cmd.append(",".join(methods))
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return {k: read_outputs(os.path.join(tmp, "out"), k, *X.shape, methods=methods) for k, X in datasets.items()}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
