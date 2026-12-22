# RU-SHAP

Code accompanying *Robust Conditional SHAP under Missingness and Contamination: Sensitivity Intervals and Attribution Reliability* by Lingling Zhang.

RU-SHAP estimates Gaussian conditional SHAP values using incomplete and contaminated background data. It also provides contamination-aware sensitivity intervals and an attribution reliability diagnostic.

## Installation

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
```

The pinned versions in `requirements.txt` correspond to the experimental environment (Python 3.13.18). For use with compatible Python package versions rather than the exact research environment, install with `python -m pip install -e '.[figures,test]'`. R is required for cellMCD, DI and TSGS. Install the R packages `cellWise` and `GSE` (versions 2.5.7 and 4.2-4 were used), and ensure `Rscript` is on the PATH.

```r
install.packages(c("cellWise", "GSE"))
```

## Example

```bash
python scripts/quickstart.py
```

The example fits the classical and robust estimators and computes conditional SHAP, sensitivity intervals and reliability scores. The Python functions `v4a()`, `fc()` and `v3()` correspond to RU-SHAP, RU-SHAP-C and the alternative row-weighting configuration, respectively.

## Reproduction

Download the public datasets and run the analysis:

```bash
bash scripts/run_all.sh
```

The complete experiments can take considerable time. For a small end-to-end run, use:

```bash
REPS=1 JOBS=1 bash scripts/run_all.sh
```

This example is for checking the workflow, not reproducing the full numerical results. Individual experiments support options such as `--reps`, `--jobs` and `--out`; use `--help` for the available arguments. Defaults and random seeds are in `configs/experiments.json`.

| Directory | Contents |
| --- | --- |
| `src/ru_shap/` | Estimators, conditional SHAP and sensitivity analysis |
| `experiments/` | Simulations, ablation, sensitivity and real-data studies |
| `baselines/` | R baseline interface |
| `scripts/` | Example, numerical checks and generation of tables and figures |
| `tests/` | Unit and regression tests |
| `data/` | Dataset instructions and checksums |

Results are written to `results/` and tables and figures to `manuscript_assets/`. These directories and downloaded datasets are excluded from the repository.

## Scope

The method uses a Gaussian conditional working model for continuous features and treats the prediction function as fixed. The full scatter estimators have not been proved Fisher-consistent. The simulated error envelope is not a guaranteed bias bound; the sensitivity intervals are not confidence intervals.
