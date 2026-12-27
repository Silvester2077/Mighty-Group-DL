# Character-level URL model

Deep Learning in Cybersecurity · Assignment 2 · Sections 1.3 and 1.4 · 27 December 2026

## 1. Run the private package

Extract the package into a fresh directory. Work inside assignment2. The URL path in predict.py needs only the local CNN, its configuration and the URL threshold. The checks also need the trusted, locally rebuilt baseline and private caches. These commands do not need the UCI CSV after installation.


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

The public notebook omits the two example outputs. The private archive includes the full executed notebook, controls, A04–A09, the fitted models, row-indexed validation and test predictions, and a URL-only models/thresholds.json. Keep the archive private. The two-key file is for a standalone demo. Merge its URL keys into the joint file without replacing the log thresholds. The original artifacts/thresholds_1.json belongs to the team reference fit. It was left unchanged.

The repository contains code and a split manifest, without the fitted baseline. For this run we reconstructed it with the supplied script and the pinned CPU environment. The rebuilt C=10 pipeline reached validation AP 0.999144075 and selected 0.2039097249507904. Its normalized diagnostic reached 0.945384553. The original team threshold 0.20078995823860168 belongs to another fit. Use the rebuilt pipeline, models/url_baseline_run.json and this run’s thresholds together. The CNN threshold is in artifacts/thresholds_2.json. The full precision values used in the comparison appear in artifacts/url_metrics.csv.

## 3. Reproducing the training stage

We used CPython 3.13.17 on Windows with CPU PyTorch and six threads. Keep the supplied private package unchanged. In a fresh checkout with the dataset verified, the following commands reconstruct the baseline separately without touching the team files.

```text
python train_baseline.py --output-root private/baseline_rebuild
python -c "from pathlib import Path; from shutil import copy2; b=Path('private/baseline_rebuild'); m=Path('models'); m.mkdir(exist_ok=True); copy2(b/'models/url_baseline.joblib', m); copy2(b/'artifacts/baseline_summary.json',m/'url_baseline_run.json')"
```

Run the notebook through cnn-baseline to reproduce training and validation. With no CNN checkpoint, cnn-train trains from scratch. Existing weights and configuration are loaded together. Numerical differences across CPU libraries can change the validation threshold. The first test evaluation was explicitly enabled with DLC_FINAL_URL_TEST=1 after model selection. Leave this variable unset for replication. For the reported test comparison use the private package and its original caches.

## 4. Integration

Use src.url_cnn.score_urls(values, model_dir) with a list of strings and a pathlib.Path. The return value is a list of scores. Apply score >= threshold at full precision. The CLI must reproduce private/url_reference.csv in order. The ten checks use reserved domains and preassigned expectations. All ten triggered alerts. There were five disagreements on negative controls and no missed positive controls. This is a functional check, with no claim of demonstrated evasions.

The report extract is in 04_report/part1_cnn_en.md. The Russian defence notes are in 05_defence/role2_ru.md. A04, A05, A06, A07, A08 and A09 correspond to cnn-model, cnn-train, cnn-curves, cnn-table, cnn-errors and cnn-controls. A05 captures the original training run. The replay prints its persisted history. A08 and A09 are private.

## References

Prasad, A., and Chandra, S. (2024). PhiUSIIL Phishing URL Dataset. UCI Machine Learning Repository, dataset 967, CC BY 4.0. For download details and transformations see URL_START.md and BASELINE.md.
