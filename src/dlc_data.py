"""Shared data helpers for the DLC Assignment 1 notebooks.

* ``load_raw``    - the eight CIC-IDS2017 files as one DataFrame (same loader as in 01_audit.ipynb)
* ``load_splits`` - the train / validation / test arrays written by 02_cleaning_splits.ipynb

Every notebook from 03 on must use ``load_splits`` so that all models see exactly the same data.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "MachineLearningCVE"
ARTIFACTS = ROOT / "artifacts"
CACHE = ARTIFACTS / "cache"          # large files, rebuilt by notebook 02, not in Git

# day -> source file. The order of this dict defines the raw row index used by the split manifest.
FILES = {
    "Mon": "Monday-WorkingHours.pcap_ISCX.csv",
    "Tue": "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wed": "Wednesday-workingHours.pcap_ISCX.csv",
    "Thu-AM": "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thu-PM": "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Fri-AM": "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Fri-PM-PortScan": "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Fri-PM-DDoS": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
}


def load_file(day, name, dtype="float32"):
    """One capture file: stripped column names, numeric columns as ``dtype``, plus a ``day`` column."""
    path = DATA_DIR / name
    header = pd.read_csv(path, nrows=0).columns
    dtypes = {c: dtype for c in header if c.strip() != "Label"}
    part = pd.read_csv(path, dtype=dtypes)
    part.columns = part.columns.str.strip()
    part["day"] = day
    return part


def load_raw(dtype="float32"):
    """All eight files concatenated in the order of ``FILES``; the index is the raw row index."""
    parts = [load_file(day, name, dtype) for day, name in FILES.items()]
    assert all(list(p.columns) == list(parts[0].columns) for p in parts), "column mismatch between files"
    df = pd.concat(parts, ignore_index=True)
    df["day"] = pd.Categorical(df["day"], categories=list(FILES), ordered=True)
    return df


def load_splits():
    """Preprocessed splits from notebook 02.

    Returns a dict with, for each of ``train`` / ``val`` / ``test``:

    * ``X_<split>``    float32 matrix, already imputed, log1p-transformed and standardised
    * ``y_<split>``    int8 vector, 0 = BENIGN, 1 = attack
    * ``meta_<split>`` DataFrame with ``raw_index``, ``Label`` (original attack label) and ``day``

    plus ``feature_names`` (list of column names of X).
    """
    if not (CACHE / "X_train.npy").exists():
        raise FileNotFoundError(
            f"{CACHE} is empty. Run notebooks/02_cleaning_splits.ipynb first: it rebuilds the splits."
        )
    out = {}
    for split in ("train", "val", "test"):
        out[f"X_{split}"] = np.load(CACHE / f"X_{split}.npy")
        out[f"y_{split}"] = np.load(CACHE / f"y_{split}.npy")
        out[f"meta_{split}"] = pd.read_parquet(CACHE / f"meta_{split}.parquet")
    out["feature_names"] = (CACHE / "feature_names.txt").read_text(encoding="utf-8").splitlines()
    return out
