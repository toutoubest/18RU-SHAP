"""Configuration and output-directory handling of the experiment scripts."""
import os
import sys

from ru_shap.experiment_utils import load_config, experiment_args, repo_root

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_published_seeds():
    assert load_config("final_sim", ROOT)["seed"] == 71717171
    assert load_config("interval_val", ROOT)["reps"] == 25
    assert repo_root(ROOT) == ROOT


def test_output_directory_is_created(tmp_path, monkeypatch):
    out = tmp_path / "nested" / "dir"
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(out), "--reps", "1"])
    args, cfg = experiment_args("clean_eval", "test", "clean_eval", start=ROOT)
    assert out.is_dir() and args.reps == 1 and args.seed == 51515151
