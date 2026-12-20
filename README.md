# DLC Assignment 1: Leakage-Free Data Preparation and MLP-Based Intrusion Detection

Course: Deep Learning in Cybersecurity (DLC), Weeks 1-2.

Team:

| Member | E-mail | Part |
|---|---|---|
| Turezhanov Meiram | 240303@astanait.edu.kz | Task 1 (data audit), Task 2 (cleaning and leakage-free splits) |
| Zhumabay Alikhan | 241517@astanait.edu.kz | Task 3 (classical baselines), Task 6 (leakage experiment) |
| Pernebay Ulan | 240210@astanait.edu.kz | Task 4 (MLP in PyTorch), Task 5 (evaluation and error analysis) |

## Data path

The dataset is **not** stored in this repository.

1. Download `MachineLearningCSV.zip` and `MachineLearningCSV.md5` from the official CIC-IDS2017 page
   ("Download this dataset", folder `CIC-IDS-2017/CSVs`).
2. Check the archive: `certutil -hashfile MachineLearningCSV.zip MD5` (Windows) or `md5sum -c MachineLearningCSV.md5` (Linux/macOS).
3. Unpack the eight CSV files into `data/MachineLearningCVE/`.

## Setup

```
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run order

| Step | Notebook | Task |
|---|---|---|
| 1 | `notebooks/01_audit.ipynb` | Task 1: data audit |
| 2 | `notebooks/02_cleaning_splits.ipynb` | Task 2: cleaning, leakage-free splits, split manifest |
| 3 | `notebooks/03_baselines.ipynb` | Task 3: logistic regression and tree-based baseline |
| 4 | `notebooks/04_mlp.ipynb` | Task 4: MLP in PyTorch |
| 5 | `notebooks/05_evaluation.ipynb` | Task 5: test-set evaluation and error analysis |
| 6 | `notebooks/06_leakage.ipynb` | Task 6: naive vs clean pipeline |

Run each notebook top to bottom, in this order.

## Seeds

Global seed: `42` (NumPy, PyTorch, scikit-learn). MLP seeds: `42, 43, 44`.

## Hardware used

Intel Core i5-11400 (6 cores / 12 threads), 16 GB RAM, Windows 10, CPU only (no GPU).

## Expected run time

To be filled in after the full run.
