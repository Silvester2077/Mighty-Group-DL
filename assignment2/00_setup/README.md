[← Assignment 2](../README.md) · [Phishing →](../01_phishing/README.md)

# 0. Data and experimental protocol

Both model pairs need the same evaluation rules. Prepare the two local datasets and define the splits and metrics before training. Sections 1.1–3.2 follow the course brief. Proposed filenames, subdirectories and command-line arguments are team choices.

## 0.1 Working directory

Run setup and project commands from `assignment2/`. All paths below are relative to that directory. Use a separate virtual environment for each team member.

Table 1. Project directories.

| Path | Purpose |
| --- | --- |
| `00_setup/` to `05_defence/` | Stage guides and three executed notebooks in directories 01–03 |
| `data/phiusiil/` | Local URL CSV |
| `data/hdfs/preprocessed/` | Local event, label and template tables |
| `src/` | Shared preprocessing, architectures, loaders and metrics |
| `models/` | Two neural networks, two baselines, vocabularies, preprocessing parameters and thresholds |
| `artifacts/` | Split manifests, evaluation tables and plots. Large temporary data belongs in `artifacts/cache/` |
| `04_report/screenshots/` | Appendix A evidence |
| `private/` | Local inputs and outputs containing URLs or logs |
| `dist/` | Extracted copy of the final submission and its ZIP |

Use Python 3.10 or newer, PyTorch, scikit-learn, NumPy, pandas, matplotlib and Jupyter. Include `ucimlrepo` if needed. Save fitted baselines with `joblib` if appropriate. Verify CPU execution first. A GPU is optional. The team can use [PyTorch](https://github.com/pytorch/pytorch) and [scikit-learn](https://github.com/scikit-learn/scikit-learn) implementations. Show how the models are assembled, trained and evaluated in the notebooks.

A Linux development environment can be prepared as follows.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch scikit-learn numpy pandas matplotlib jupyterlab joblib
python -m pip check
python -m jupyter lab
```

On Windows, activate the environment in PowerShell with `.\.venv\Scripts\Activate.ps1`. Record the Python version, pin tested packages in this assignment’s `requirements.txt` and repeat installation in a clean environment. Verify dependencies before reusing any from the repository root.

## 0.2 Data sources

### 0.2.1 PhiUSIIL Phishing URL Dataset

Download [UCI dataset 967](https://archive.ics.uci.edu/dataset/967/phiusil%2Bphishing%2Burl%2Bdataset) and extract `PhiUSIIL_Phishing_URL_Dataset.csv` to `data/phiusiil/`. The brief also allows `fetch_ucirepo(id=967)`. Verify row alignment between features and targets if using that loader.

- UCI lists 235,795 observations. Print the count read from the file.
- Keep `URL`, `Domain` and `label` plus a stable source row ID for split checks.
- Count missing values, empty URLs and empty domains before making changes. Investigate any read error before proceeding.
- The source assigns `1` to legitimate URLs and `0` to phishing URLs. Verify that both labels occur, then apply `y = 1 - label` exactly once. Compare class counts before and after inversion.
- Keep all dataset and control URLs offline. Do not visit them, send network or DNS requests, fetch HTML or register domains. Display examples as inactive text in the report.

Credit A. Prasad and S. Chandra, the dataset title, UCI, 2024 and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) in the references. Document the transformations.

### 0.2.2 Loghub HDFS v1

Download [HDFS_v1.zip from Zenodo](https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1) from the [Loghub collection](https://github.com/logpai/loghub). Use the preprocessed v1 tables. Reprocessing the raw log is unnecessary.

Table 2. HDFS source tables.

| File | Required fields | Purpose |
| --- | --- | --- |
| `Event_traces.csv` | `BlockId` and `Features` | Recover each block’s events in original order |
| `anomaly_label.csv` | `BlockId` and `Normal` or `Anomaly` | Obtain the block label |
| `HDFS.log_templates.csv` | Event ID and event text | Interpret individual decisions |

The [HDFS v1 description](https://github.com/logpai/loghub/blob/master/HDFS/README.md) also refers to `HDFS_templates.csv`. If filenames differ, inspect the contents, verify the mapping between event codes and text and record the actual path in the README. Do not infer the mapping from row position alone.

Preserve `BlockId` as a string. Map `Normal` to 0 and `Anomaly` to 1. The source contains approximately 575,000 blocks, about 2.9% of them anomalous. After validating the join, select **exactly 150,000** blocks using [Section 2.1](../02_logs/README.md#split). Exclude the remaining blocks from training, vocabulary selection and evaluation.

Follow the [Loghub terms](https://github.com/logpai/loghub/blob/master/LICENSE) for educational use. Cite the repository and the papers by Xu et al. (SOSP 2009) and Zhu et al. (ISSRE 2023) listed in the HDFS description. Keep dataset copies out of the distribution.

## 0.3 Shared protocol

Table 3. Use of each data split.

| Split | Purpose | Restriction |
| --- | --- | --- |
| Training, 70% | Fit models, class weights, vocabularies and TF-IDF. Select truncation lengths | Exclude information from held-out targets |
| Validation, 15% | Select parameters, epoch and threshold. Check formatting sensitivity | Keep selection scores separate from final performance |
| Test, 15% | One final evaluation, error analysis and specified diagnostics | Freeze all settings and thresholds before evaluation |

1. Use seed 42 in Python, NumPy, PyTorch, split procedures, sampling and shuffling. Record library versions and device.
2. Use identical source rows for each model pair. Group URLs by domain and HDFS data by block.
3. Separate descriptive statistics from model selection. Fit learned transformations on training data only and freeze vocabularies before validation or testing.
4. Save validation predictions. Choose a separate F1-maximising threshold for each model. The proposed tie rule takes the highest such threshold. Set the rule in advance and preserve full precision.
5. Save preprocessing settings, best weights and thresholds before the single main test run. Derive tables, errors and forecasts from saved predictions. Log shuffling and the two script demonstrations are separate checks of frozen models.
6. Maintain `artifacts/url_split.json` and `artifacts/hdfs_split.json`. Record the source version or checksum, seed, row order, split method, sizes, class counts, overlaps and ID-list checksums. Document the HDFS sampling method. Store a compact mapping of source row IDs to splits without raw URLs or log text.

## 0.4 Metrics

Class `1` denotes a threat and `0` an ordinary input. Raise an alert when `score >= threshold`. Interpret a score as a calibrated probability only after checking calibration.

Table 4. Evaluation metrics.

| Metric | Calculation | Interpretation |
| --- | --- | --- |
| PR-AUC | `average_precision_score(y, scores)` as in Assignment 1 | Ranking of threats across decision thresholds |
| Precision | `TP / (TP + FP)` | Fraction of alerts that are real threats |
| Recall | `TP / (TP + FN)` | Fraction of real threats detected |
| F1 | `2TP / (2TP + FP + FN)` | Harmonic mean of precision and recall |
| FPR | `FP / (FP + TN)` | Fraction of ordinary inputs flagged in error |

TP counts detected threats, FN counts misses, FP counts false alarms and TN counts correctly cleared inputs. In the confusion matrix ordered by `[0, 1]`, rows contain true classes and columns contain predicted classes.

State that PR-AUC uses [average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) on continuous scores. Trapezoidal integration can yield a different value. If the instructor specifies another convention, apply it consistently. For undefined metrics, report the subgroup size, `N/A` and the reason, such as an empty group or missing class.

## 0.5 Neural network training

Table 5. Common training settings.

| Setting | Value |
| --- | --- |
| Loss | [BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html) with `pos_weight = N_negative_train / N_positive_train` computed separately for each dataset |
| Optimiser | Adam, `lr = 0.001` |
| Batch size | 256 |
| Maximum epochs | 10 |
| Early stopping | Two consecutive epochs without improvement in validation PR-AUC |
| Checkpoint | Save weights on improvement and restore the best epoch before choosing a threshold |
| Output | One logit per input. Pass the logit to the loss and apply sigmoid once for scoring |

Record training loss and validation PR-AUC per epoch. Label plot axes and mark the best epoch. Use `eval()` and disable gradients during validation and inference. Count trainable parameters directly from the model. Record the count, vocabulary size, input length, configuration and best epoch.

Before training, have another team member or a clean run reproduce the split indices, label mapping and class order. Resolve any discrepancy first.
