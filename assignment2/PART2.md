# Part 2 · HDFS anomaly detection

Run from `assignment2/`. The notebook is [02_logs/part2_logs.ipynb](02_logs/part2_logs.ipynb). The results and the three case explanations are in [04_report/part2_logs_en.md](04_report/part2_logs_en.md).

## Environment and data

Use a separate CPython 3.13.14 environment. The recorded CPU run used two PyTorch threads. Part 1 pins other versions of scikit-learn and NumPy. Retain the original environments for training and baseline deserialization. The standalone GRU scorer uses only PyTorch and the standard library.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-logs.txt
.\.venv\Scripts\python.exe -m pip check
```

The commands below assume that environment is active. Download [Loghub HDFS_v1](https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1) from [Loghub](https://github.com/logpai/loghub). The archive has 186645559 bytes and MD5 `76a24b4d9a6164d543fb275f89773260`. Copy the three unchanged files from `preprocessed/` to `data/hdfs/`:

- Event_traces.csv
- anomaly_label.csv
- HDFS.log_templates.csv

The manifest checks SHA-256 for each file, the join, sample, split membership, class counts and ordered block IDs. The data loader ignores the auxiliary label in the traces file. It keeps event IDs and their repetitions. The test subset flag is computed on complete tuples and retained by BlockId in the private predictions.

## Replay the reported results

Restore the trusted Part 2 handoff under `assignment2/`. Keep the models and private CSVs outside public Git. Use the recorded model with the recorded thresholds. Never deserialize an untrusted joblib file.

```powershell
python 02_logs/check_logs.py
python -m jupyter lab 02_logs/part2_logs.ipynb
```

Run all cells with the Part 2 kernel. The default path reads the hashed test cache and rebuilds tables and charts without scoring the test set again. A public checkout without the private package still contains the complete executed notebook, curves, metric tables and run history. Missing cache files stop evaluation. Recover them from the original run.

## Reproduce training without touching the existing run

In a separate clean copy, retain the source, CSVs and `artifacts/hdfs_split.json`. Use an empty models and private directory. Keep the published results elsewhere, including log_run.json, thresholds_3.json, log_metrics.csv and log_order.json. Run `python train_logs.py`. This performs only training and validation. Compare the new history and validation results with the published run. Libraries and CPU kernels can affect exact values. Do not mix a replay checkpoint with a previous threshold or re-evaluate an already used test set.

For the initial experiment only, after freezing the training choices, the first evaluation used `frozen_test(parts['test'], allow_first=True)` and `summarize` from `src/log_evaluation.py`. The notebook exposes the same initial operation via the DLC_FINAL_LOG_TEST environment variable set to 1. Leave it unset for every replay. Both models share one immutable test cache. The order experiment is the specified paired intervention on those same blocks.

## Model interface

- `src.log_data.load_logs()` returns splits keyed by train, val and test, a template lookup and the manifest. Each split contains BlockId, y and an ordered tuple seq. Only test has the Boolean unseen column.
- `src.log_rnn.score_events(values, model_dir)` accepts one whitespace-separated string per block. It returns continuous sigmoid scores in input order, including duplicates. It loads log_rnn.pt and log_config.json on CPU. Empty sequences raise an error. Unknown IDs map to 1, padding is 0, and the first 277 IDs are retained.
- `artifacts/thresholds_3.json` supplies log_rnn and log_baseline at full precision. Compare using >=. No global thresholds file is modified. The baseline bundle contains model and vocab. Column index equals token index minus two.
- `artifacts/log_metrics.csv` follows the team's model, subset, n, threshold, pr_auc, f1, precision, recall, fpr, tn, fp, fn, tp schema. The private test cache includes scores for every test BlockId, so a future handover can look up selected IDs without a new benchmark.
- For defence, keep the full dataset locally. Exclude datasets, private caches and the source ZIP from the submission. Include both trusted log models and their configuration and thresholds. The team must retain the cache separately for exact replay.
