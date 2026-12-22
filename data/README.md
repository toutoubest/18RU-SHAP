# Datasets

Run `python experiments/real_data/download_data.py` from the repository root to download the files into `data/raw/` and verify their SHA256 checksums. The files are not included in this repository.

| File | UCI dataset |
| --- | --- |
| `pima.csv` | Pima Indians Diabetes |
| `concrete.csv` | Concrete Compressive Strength |
| `german.csv` | Statlog German Credit |
| `winequality-red.csv` | Wine Quality (red) |

The script records the GitHub mirror URLs. Check the original dataset terms before redistribution. The analysis expects the mirror files' column order and CSV format. Preprocessing is performed in the real-data experiment scripts.
