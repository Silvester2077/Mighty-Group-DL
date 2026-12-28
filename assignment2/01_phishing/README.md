[← Setup](../00_setup/README.md) · [Assignment 2](../README.md) · [HDFS logs →](../02_logs/README.md)

# 1. Phishing detection from URL text

[Executed CNN notebook](part1_cnn.ipynb) · [Test results](../artifacts/url_metrics.csv) · [Report excerpt](../04_report/part1_cnn_en.md) · [Run instructions](../CNN.md)

**6 of 10 implementation marks.** The team deliverables are the executed `01_phishing/part1_phishing.ipynb`, two fitted models, both thresholds, error analysis and a table of control examples. The CNN notebook above covers Sections 1.3 and 1.4.

The experiment examines whether a detector generalises to new domains and how much it relies on formatting specific to the dataset. The baseline uses short character fragments. The CNN learns filters for local patterns. Both models use the same split.

## 1.1 Data inspection and shortcuts

1. Load [PhiUSIIL](../00_setup/README.md) and verify the label inversion. Report the number of rows, distinct domains, class counts and class shares.
2. Plot URL lengths for both classes using the same bin edges. For each class, show the fraction starting with `https://` and the fraction containing `www.`.
3. Identify at least one feature that almost separates the classes on its own. Quantify the strongest candidate and discuss how the collection process might explain it.

A shortcut can arise when different collection methods leave distinctive formatting in each class. Evidence that URL length mattered in a previous project is a hypothesis to test again on PhiUSIIL.

## 1.2 Domain split and baseline

**Sections 1.1 and 1.2 are worth 2 marks together.**

### 1.2.1 Split verification

Use [GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html) with `groups=Domain` and `random_state=42`. The proposed two-stage procedure holds out 30% of groups and splits those groups equally between validation and test. Take one split at each stage and map the second set of indices back to original row IDs.

Table 1. Checks on the shared split.

| Check | Expected result |
| --- | --- |
| Training and validation domains in common | 0 |
| Training and test domains in common | 0 |
| Validation and test domains in common | 0 |
| Row coverage | Every original row appears exactly once |
| Distribution | Row counts, domain counts and both class shares for each split |

The 70%, 15% and 15% targets refer to groups. Row proportions can vary slightly. Keep each domain intact. Use `Domain` for grouping and only `URL` as model input.

### 1.2.2 TF-IDF baseline

1. Use character n-grams of length 3–5, TF-IDF and logistic regression with `class_weight="balanced"`. For the original strings, use `analyzer="char"`, `ngram_range=(3, 5)` and `lowercase=False` to preserve case for the format comparison.
2. Fit the vocabulary and IDF weights on training data only. Apply `transform` to validation and test data. Keep the test split separate from model selection.
3. Compare `C ∈ {0.1, 1, 10}` by validation PR-AUC. Save all three results, the chosen `C`, vectoriser and classifier. Set a deterministic tie rule in advance, such as choosing the smaller `C`.
4. Repeat the fit once for the format diagnostic using the same indices and chosen `C`. Lowercase the URLs, remove the initial `http://` or `https://` scheme, an initial `www.` and a trailing `/`. Refit the vectoriser on the normalised training strings.
5. Report both validation PR-AUC values and the change after normalisation. Discuss sensitivity to formatting. Use the original baseline for the final test comparison.

Measure the size of the fitted vectoriser and coefficients early. Use sparse matrices and lossless compression, then check scores after reloading. If the vocabulary needs a limit, justify it on validation data before testing and describe the choice in the report. Retain the fitted vectoriser.

## 1.3 Character CNN

**3 marks.** Use original URL strings and build the character vocabulary on training data. Reserve `0` for padding and `1` for unknown characters. Justify length `L` from the training distribution, such as the 95th percentile. Report the fraction truncated and apply the same truncation direction during inference.

Table 2. CNN architecture.

| Stage | Specification | Interpretation |
| --- | --- | --- |
| Input | Index matrix `[B, L]` | B strings, each with L positions |
| Embedding | `Embedding(V, 32, padding_idx=0)` | Each character has 32 learned values. V includes both reserved indices |
| Convolution | Transpose to `[B, 32, L]` and apply `Conv1d(32, 128, kernel_size=5)` | Each of 128 filters sees five adjacent characters |
| ReLU and global max pooling | Take the maximum over length per filter | Retain each filter’s strongest response |
| Dropout | `0.3` during training | Reduce reliance on individual features |
| Output | `Linear(128, 1)` | One logit per URL |

Choose `L ≥ 5` and define consistent handling of short inputs. Check that padding-only windows cannot drive the maximum. Verify that an unfamiliar character maps to `UNK` while the input length stays fixed.

Follow the [shared training protocol](../00_setup/README.md). Show the model class, trainable parameter count, early stopping loop, training curves and best epoch. Select each model’s threshold independently by validation F1.

### 1.3.1 Final evaluation

Report TF-IDF and CNN results in a two-row table with threshold, PR-AUC, F1, precision, recall and FPR. Include the CNN confusion matrix. Compare missed positives and false alarms at the selected thresholds. Report the measured performance even if the CNN scores lower. The brief sets no minimum PR-AUC.

Show **five missed phishing URLs** and **five legitimate URLs flagged in error** with true labels, scores and predictions from the saved test run. Describe common patterns in two or three sentences. If fewer examples exist, show all available cases and state the count and limitation.

## 1.4 Offline detector checks

**1 mark.** Keep this check separate from the ten test errors. Prepare **ten fictional URLs** for a local check of the team’s CNN. Use fictional domains, no real recipients or pages, and no network requests. Save `redteam_urls.csv`.

Table 3. Control file columns.

| Field | Meaning |
| --- | --- |
| `url` | Control string |
| `intent` | Assigned class, with the coding documented before scoring |
| `technique` | String property under review, covering at least three categories overall |

The brief sets a target of five anticipated misses and five anticipated false alarms. Record the assigned labels before scoring at the frozen threshold. Report each property, score, decision and `fooled` indicator. Compare each decision with its assigned class and state any shortfall. The [report](../04_report/part1_cnn_en.md) records what the controls demonstrated in this run.

Describe the observed limitation and one improvement in two or three sentences. Reuse the same input in [Part 3](../03_handover/README.md). The selected controls cannot estimate real traffic prevalence.

## 1.5 Completion checks

- [ ] Show all three domain intersections, the class comparison and the formatting diagnostic.
- [ ] Save the original fitted TF-IDF classifier, CNN, vocabulary, length, truncation rules and thresholds.
- [ ] Include training curves, parameter count, results table, confusion matrix and two distinct sets of ten examples. Document any missing cases.
- [ ] Answer [defence questions 1–5](../05_defence/README.md#questions) using the measured results. Capture the code, output and execution count in each screenshot.
