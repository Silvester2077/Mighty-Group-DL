# Character-level URL model

Deep Learning in Cybersecurity · Assignment 2 · Sections 1.3 and 1.4 · 27 December 2026

## 1. Run the private package

Start with a clean local copy of this branch. Extract the 14 files from the Part 3 ZIP into its assignment2 directory. The ZIP paths start at models/, private/, 01_phishing/ and 04_report/, with the two control CSVs at the root. The private notebook replaces the public copy in this local directory only. Keep the executed copy out of Git. If a team configuration already contains log thresholds, keep it separate and copy only the two URL values into it.

Run these commands from assignment2. The program and shared modules come from the branch. The tests run offline without the UCI CSV once the dependencies are installed.

```text
python -m pip install -r requirements-cnn.txt
python -m pip check
python 01_phishing/check_cnn.py
python predict.py --input redteam_urls.csv --output redteam_scored.csv
```

For a full notebook replay place the original UCI 967 CSV in data/phiusiil and run the commands below. Add --download to the verification command only if the official dataset is missing. The shared loader downloads the UCI archive and checks its hash. No sample link is opened.

```text
python -m src.url_data --verify
python -m jupyter lab 01_phishing/part1_cnn.ipynb
```

The test cell checks both fitted models, exact validation thresholds, split identity and prediction checksum. A replay reads private/url_test_predictions.csv. Preserve it together with private/url_test_run.json. A hash mismatch requires recovering the matching files. Do not tune settings on the test results.

## 2. Files and scope

The public notebook omits the two example outputs. The private package contains the full executed notebook, both fitted URL models and their settings, validation and test predictions indexed by row ID, the test run record, the reference scores, both control CSVs and screenshots A08 and A09. Screenshots A04–A07 and the aggregate test metrics are on this branch. The two entries in models/thresholds.json apply to this pair of models. Keep the package private.

Table 1. Thresholds selected by validation F1, at the precision stored in JSON.

| Fit | Threshold | Record | Used in the cached test comparison |
| --- | --- | --- | --- |
| TF-IDF reference from Section 1.2 | 0.20078995823860168 | artifacts/thresholds_1.json | No |
| Rebuilt TF-IDF in the package | 0.2039097249507904 | models/url_baseline_run.json | Yes |
| Character CNN in the package | 0.17199677228927612 | artifacts/thresholds_2.json | Yes |

The shared repository supplied code and a split manifest. We rebuilt the baseline with the supplied script and pinned CPU environment. The C=10 pipeline reached validation AP 0.999144075. The normalized diagnostic reached 0.945384553. Keep the rebuilt pipeline, its validation record and its threshold together. The field test_scored in models/url_baseline_run.json describes the validation-only training stage. The later joint evaluation is recorded in private/url_test_run.json. The exact test metrics appear in artifacts/url_metrics.csv.

## 3. Reproducing the training stage

We used CPython 3.13.17 on Windows with CPU PyTorch and six threads. Keep the supplied private package unchanged. In a fresh checkout with the dataset verified, the following commands reconstruct the baseline separately without touching the team files.

```text
python train_baseline.py --output-root private/baseline_rebuild
python -c "from pathlib import Path; from shutil import copy2; b=Path('private/baseline_rebuild'); m=Path('models'); m.mkdir(exist_ok=True); copy2(b/'models/url_baseline.joblib', m); copy2(b/'artifacts/baseline_summary.json',m/'url_baseline_run.json')"
```

Run the notebook through cnn-baseline to reproduce training and validation. With no CNN checkpoint, cnn-train trains from scratch. Existing weights and configuration are loaded together. Numerical differences across CPU libraries can change the validation threshold. The first test evaluation was explicitly enabled with DLC_FINAL_URL_TEST=1 after model selection. Leave this variable unset for replication. For the reported test comparison use the private package and its original caches.

## 4. Integration

Use src.url_cnn.score_urls(values, model_dir) with a list of strings and a pathlib.Path. The return value is a list of scores. Apply score >= threshold at full precision. The CLI preserves url, intent and technique and appends only score and alert. The notebook derives fooled by comparing alert with intent. The offline check compares ordered scores with private/url_reference.csv within an absolute tolerance of 0.000001 and requires exact agreement on alerts.

### 4.1 Section 1.4 coverage

The brief asks for five successful evasions and five false alarms. Ten reserved-domain controls covered five string properties. The CNN alerted on all ten. It missed zero of five assigned positives and flagged all five assigned negatives. These assigned labels measure agreement with synthetic expectations. They cannot verify malicious intent or legitimacy. The requested red-team outcome remains incomplete. The held-out errors in A08 belong to Section 1.3 and are separate from these checks.

See the [report extract](04_report/part1_cnn_en.md) and the [defence notes](05_defence/role2_en.md). A04, A05, A06, A07, A08 and A09 correspond to cnn-model, cnn-train, cnn-curves, cnn-table, cnn-errors and cnn-controls. A05 captures the original training run. The replay prints its persisted history. A08 and A09 are private.

## References

Prasad, A., and Chandra, S. (2024). PhiUSIIL Phishing URL Dataset. UCI Machine Learning Repository, dataset 967, CC BY 4.0. For download details and transformations see URL_START.md and BASELINE.md.
