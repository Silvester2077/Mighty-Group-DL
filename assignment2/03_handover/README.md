[← HDFS logs](../02_logs/README.md) · [Assignment 2](../README.md) · [Report and archive →](../04_report/README.md)

# 3. Inference script and alert forecast

**1 implementation mark.** The script is also part of the 10-mark individual defence. The team deliverables include `predict.py`, an executed `03_handover/part3_handover.ipynb`, two saved outputs, forecasts for both streams and a management brief.

## 3.1 Program requirements

Each run accepts one CSV type. Identify the input from its header, load the matching fitted network, apply the notebook preprocessing and append two columns. The proposed format uses UTF-8, commas and standard CSV quoting. Event IDs are space-separated by default. If the instructor provides a different format, verify parsing on one example before the demonstration.

Table 1. Input handling and output fields.

| Condition | Expected behaviour |
| --- | --- |
| `url` column | Process the string locally with the character CNN |
| `events` column | Use the chosen GRU or LSTM. One cell may contain `E5 E22 E5 E11 E9` |
| Other input columns | Preserve names, values, duplicates, leading zeros in IDs and row order |
| `score` | A finite value from 0 to 1 after sigmoid |
| `alert` | Integer 1 if `score >= threshold` and 0 otherwise. Use the selected model’s threshold |
| Missing or ambiguous input type, conflicting output names or empty object | Stop with a clear error identifying the row or column. Preserve the input file |
| Missing weights or vocabulary | Name the missing file. Never substitute a randomly initialised model |

### 3.1.1 Model files

The course specifies the required contents. The team proposes the following internal filenames.

Table 2. Files for the joint submission.

| Path | Contents |
| --- | --- |
| `models/url_cnn.pt` | Best CNN weights |
| `models/log_rnn.pt` | Best GRU or LSTM weights |
| `models/url_baseline.joblib` | Fitted TF-IDF and logistic regression pipeline |
| `models/log_baseline.joblib` | Count column order and fitted logistic regression |
| `models/url_config.json` | Character vocabulary, PAD and UNK indices, length, truncation, normalisation and CNN architecture |
| `models/log_config.json` | Event vocabulary, length, truncation or window policy, network type and parameters |
| `models/thresholds.json` | Four thresholds with exact model keys, selection criterion and comparison rule |

Save weights without the optimiser. Load trusted files only and support CPU loading. Call `eval()` and disable gradients before scoring. Resolve resources relative to `predict.py`. Keep vocabulary and preprocessing fixed after training.

Share input preparation and model loading functions between notebooks and script so that decisions agree after a restart. The script must run offline without source datasets or a running Jupyter session.

### 3.1.2 Required runs

Run the following commands from `assignment2/` or the extracted team package once both models are available.

```bash
python predict.py --input redteam_urls.csv --output redteam_scored.csv
python predict.py --input hdfs_20.csv --output hdfs_20_scored.csv
```

1. Reuse the **ten controls from Section 1.4**. The output columns are `url,intent,technique,score,alert`. Compute `fooled` in the notebook so that the script adds exactly two columns.
2. Sample **20 distinct random HDFS test blocks** with seed 42. Save `BlockId,events`, the list of selected IDs and the results with `score,alert`. Retain the random sample regardless of its results.
3. In the third notebook, show the commands, first rows of both outputs and row-by-row checks against the original predictions. Count discrepancies. A proposed absolute score tolerance on one platform is `1e-6`. All decisions must match exactly.
4. Keep both CSV pairs locally for the ZIP. Exclude instructor material, raw datasets and private examples from public Git.

### 3.1.3 Pre-demonstration checks

Table 3. Inference tests.

| Test | Expected outcome |
| --- | --- |
| Clean start | Both CSVs run independently without retraining |
| Ten URLs and twenty blocks | Outputs contain 10 and 20 rows with all expected columns |
| Unfamiliar character or event | Use UNK and retain the vocabulary size |
| Mixed lengths and duplicates | Preserve one output per input in the original order |
| Score exactly equal to threshold | Apply the documented `>=` rule |
| Different working directory | Resolve models relative to the script |
| Invalid input | Explain the error and leave the input unchanged |

## 3.2 Forecast per 10,000 inputs

For URLs, use the held-out domain results. For logs, describe the expected mix of incoming blocks. The main scenario can use the full test set, with `unseen` blocks as a separate scenario. Give expected PR-AUC and the number of **all** alerts per 10,000 for each stream. State the assumptions and discuss changes in threat prevalence.

Table 4. Forecasts from the original test confusion matrix.

| Quantity | Calculation |
| --- | --- |
| Total alerts per 10,000 inputs | `10,000 × (TP + FP) / N` |
| False alarms per 10,000 inputs | `10,000 × FP / N` |
| False alarms per 10,000 ordinary inputs | `10,000 × FPR` |
| Number of inputs in this stream or subset | `N = TP + FP + TN + FN` |

If the expected prevalence is `p` and operating characteristics stay stable, the expected alert count is `10,000 × (p × recall + (1 − p) × FPR)`. Expected false alarms are `10,000 × (1 − p) × FPR`. PR-AUC can change with prevalence. Using test PR-AUC as a forecast assumes comparable data.

For example, a sample of 1,000 inputs with 30 true positives, 10 false positives, 5 misses and 955 true negatives projects to 400 alerts per 10,000, including 100 false alarms. Use the team’s actual measurements in the report.

The script classifies individual URLs. A forecast per email should state the assumption of one checked URL per email when email-level data is unavailable. Multiple URLs per email require an explicit rule for combining decisions.

### 3.2.1 CISO brief

Write **100–150 words in English** for the Chief Information Security Officer. Recommend an action for each detector. Include the expected false alarms per 10,000 emails, the main limitation in Section 1.4 and one next step. Support the recommendation with measured comparisons against the baselines. A pilot is appropriate if deployment evidence is limited.

## 3.3 Completion checks

- [ ] Check that the script adds only `score` and `alert` and matches both notebooks.
- [ ] Save both outputs and show their first rows in screenshots.
- [ ] Forecast both streams before the defence and distinguish total alerts from false alarms.
- [ ] Check the brief’s word count and prepare an answer to [defence question 9](../05_defence/README.md#questions).
