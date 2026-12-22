"""Shared configuration and command-line options."""
import argparse
import json
import os


def repo_root(start=None):
    """Directory containing configs/experiments.json, searched upwards from `start` (default: current directory)."""
    d = os.path.abspath(start or os.getcwd())
    while True:
        if os.path.exists(os.path.join(d, "configs", "experiments.json")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            raise FileNotFoundError("configs/experiments.json not found; run from inside the repository")
        d = parent


def load_config(name, start=None):
    with open(os.path.join(repo_root(start), "configs", "experiments.json")) as fh:
        cfg = json.load(fh)
    out = dict(cfg[name])
    out.setdefault("jobs", cfg.get("jobs", 2))
    return out


def experiment_args(name, description, default_out, start=None):
    """Parse common experiment options and create the output directory."""
    cfg = load_config(name, start)
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--seed", type=int, default=cfg.get("seed"), help="base seed (default: published value)")
    ap.add_argument("--reps", type=int, default=None, help="cap on replications per setting (default: published value)")
    ap.add_argument("--only", default=None, help="run only settings whose name contains this string")
    ap.add_argument("--jobs", type=int, default=cfg["jobs"], help="parallel workers")
    ap.add_argument("--out", default=os.path.join(repo_root(start), "results", default_out), help="output directory")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    return args, cfg


def cap(n, reps):
    return n if reps is None else min(n, reps)


def keep(name, only):
    return only is None or only in name
