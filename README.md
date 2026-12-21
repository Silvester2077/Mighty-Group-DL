# DLC Assignment 1: Leakage-Free Data Preparation and MLP-Based Intrusion Detection

Course: Deep Learning in Cybersecurity (DLC), Weeks 1-2.

Team:

| Member | E-mail | Part |
|---|---|---|
| Turezhanov Meiram | 240303@astanait.edu.kz | Task 1 (data audit) |
| Pernebay Ulan | 240210@astanait.edu.kz | Task 3 (classical baselines), Task 4 (MLP in PyTorch) |
| Zhumabay Alikhan | 241517@astanait.edu.kz | Task 5 (evaluation and error analysis), Task 6 (leakage experiment) |
| Yurin Nikita | 240240@astanait.edu.kz | Task 2 (cleaning and leakage-free splits) |

## Data path

The dataset is **not** stored in this repository.

1. Download `MachineLearningCSV.zip` and `MachineLearningCSV.md5` from the official CIC-IDS2017 page
   ("Download this dataset", folder `CIC-IDS-2017/CSVs`) and put both into `data/`.
2. Check the archive: `certutil -hashfile data\MachineLearningCSV.zip MD5` (Windows) or
   `md5sum data/MachineLearningCSV.zip` (Linux/macOS). The value must be equal to the one in the `.md5` file:
   `4f83860afbf29cac8163854095bf6cf7`. The `.md5` file names the archive `MachineLearningCVE.zip`, so
   `md5sum -c` does not find it: compare the two values by eye.
3. Unpack the archive into `data/`. The eight CSV files must be in `data/MachineLearningCVE/`.

## Setup

```
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

## Run order

| Step | Notebook | Task | Run time |
|---|---|---|---|
| 1 | `notebooks/01_audit.ipynb` | Task 1: data audit | about 1.5 min |
| 2 | `notebooks/02_cleaning_splits.ipynb` | Task 2: cleaning, leakage-free splits, split manifest | about 2 min |
| 3 | `notebooks/03_baselines.ipynb` | Task 3: logistic regression and tree-based baseline | about 1 min 22 s (i5-12450H, CPU) |
| 4 | `notebooks/04_mlp.ipynb` | Task 4: MLP in PyTorch | about 3 min 44 s (i5-12450H, CPU) |
| 5 | `notebooks/05_evaluation.ipynb` | Task 5: test-set evaluation and error analysis | about 7 s (i5-12450H, CPU) |
| 6 | `notebooks/06_leakage.ipynb` | Task 6: naive vs clean pipeline | about 1 min 22 s (i5-12450H, CPU) |

Run each notebook top to bottom, in this order. Notebook 02 must be run before notebooks 03-06: it writes
the preprocessed splits to `artifacts/cache/` (about 0.7 GB, not stored in Git).

To run a notebook from the command line:

```
jupyter nbconvert --to notebook --execute --inplace notebooks/02_cleaning_splits.ipynb
```

## Outputs of Tasks 1-2

| File | Content |
|---|---|
| `artifacts/audit_table.csv` | Audit table: one row per finding, with count and conclusion |
| `artifacts/audit_issues_per_day.csv`, `artifacts/audit_issues_per_label.csv` | Every problem counted per day and per label |
| `artifacts/split_manifest.npz` | One code per raw row: `-1` removed, `0` train, `1` validation, `2` test |
| `artifacts/split_manifest.json` | Seed, dropped columns, row counts, label counts and hash checksum per split |
| `artifacts/cache/` | Preprocessed splits for notebooks 03-06 (rebuilt by notebook 02) |

The raw row index of the manifest is the row number after the eight files are concatenated in the order
given in `src/dlc_data.py` (`FILES`).

To check that your splits are the same as ours, run notebook 02 and then `git status`. The file `artifacts/split_manifest.npz` must not be listed as modified.

The screenshots for Appendix A of the report are in `report/screenshots/`: `A1`-`A7` for Tasks 1-2, `A8`-`A15` for Tasks 3-4, and `task5_*`, `task6_*` for Tasks 5-6.

## Changes made to the data

* The full dataset is used (no subsampling). Numeric columns are read as `float32`.
* 7 columns that are exact copies of another column are dropped, and `Destination Port` is dropped.
* Window size `-1` is replaced by 0 and marked in two new flag columns.
* Other negative values and Infinity are treated as missing and imputed with the training median.
* Exact duplicates and all rows with conflicting labels are removed before the split.

The counts for each step are printed in `notebooks/02_cleaning_splits.ipynb`.

## Using the splits in notebooks 03-06

All models must use the same splits and preprocessing. Load them like this:

```python
import sys
from pathlib import Path

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
from src.dlc_data import SEED, load_raw, load_splits

d = load_splits()
X_train, y_train = d["X_train"], d["y_train"]     # float32 matrix, already imputed and scaled; 0 = BENIGN, 1 = attack
X_val, y_val = d["X_val"], d["y_val"]             # for hyperparameters, early stopping and the threshold
X_test, y_test = d["X_test"], d["y_test"]         # use once, in Task 5
meta_test = d["meta_test"]                        # original attack label and day of every test row
```

`load_raw()` returns the raw, uncleaned data: 2,830,743 rows, 78 features read as float32, plus the columns `Label` and `day`. It is used by the naive pipeline of Task 6. The row number of this table is the `raw_index` stored in the split manifest.

## Seeds

Global seed: `42` (NumPy, PyTorch, scikit-learn). MLP seeds: `42, 43, 44`.

## Hardware used

Tasks 1-2 (notebooks 01-02): Intel Core i5-11400 (6 cores / 12 threads), 16 GB RAM, Windows 10. The same notebooks were also run on a laptop with an Intel Core i5-12500H and 16 GB RAM (Windows 11); the split manifest was identical.

Tasks 3-6 (notebooks 03-06): Intel Core i5-12450H, see the run times in the table above.

No GPU was used for any result. A full run of the six notebooks takes about 10 minutes.

## Extra check of the boosting baseline

```
python scripts/check_boosting_iterations.py
```

Run it after notebook 03 (about 10 s). The script loads the boosting model saved by notebook 03 and scores the
validation split after every boosting iteration. It writes `artifacts/boosting_staged_val_ap.csv` and
`artifacts/figures/boosting_staged_val_ap.png`. It does not refit anything and never reads the test split.
The validation PR-AUC peaks at iteration 44 (0.99983) and falls to 0.99709 at iteration 100, which explains why
the full fit is weaker than the 200,000-row search fit. The reported Task 5 and Task 6 results were not changed;
the finding is discussed in the report.
