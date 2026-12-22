"""Download the four datasets and check their SHA256 hashes against data/SHA256SUMS."""
import hashlib
import os
import sys
import urllib.request

from ru_shap.experiment_utils import repo_root

SOURCES = {
    "pima.csv": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
    "concrete.csv": "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/concrete.csv",
    "german.csv": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/german.csv",
    "winequality-red.csv": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/winequality-red.csv",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(force=False):
    root = repo_root(os.path.dirname(os.path.abspath(__file__)))
    raw = os.path.join(root, "data", "raw")
    os.makedirs(raw, exist_ok=True)
    expected = dict(line.split()[::-1] for line in open(os.path.join(root, "data", "SHA256SUMS")) if line.strip())
    ok = True
    for name, url in SOURCES.items():
        path = os.path.join(raw, name)
        if force or not os.path.exists(path):
            print(f"downloading {name} from {url}")
            urllib.request.urlretrieve(url, path)
        got = sha256(path)
        status = "OK" if got == expected[name] else "CHECKSUM MISMATCH"
        ok &= got == expected[name]
        print(f"{name}: {status}")
    if not ok:
        sys.exit("one or more files do not match the published checksums")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
