# Character CNN for phishing URL detection

Deep Learning in Cybersecurity · Assignment 2 · Sections 1.3 and 1.4 · 27 December 2026

## 1. Live demonstration

Open the executed copy of [the CNN notebook](../01_phishing/part1_cnn.ipynb) in the private package. Run both commands from `assignment2`. The first checks the saved results without the original dataset. The second reads a CSV with a `url` column and adds a score and a decision to each row. For a new file, change the input path and choose a fresh output name.

```bash
python 01_phishing/check_cnn.py
python predict.py --input redteam_urls.csv --output demo.csv
```

The CNN raises an alert when the full score is at least `0.17199677228927612`. Equality counts as an alert. The demonstration runs offline using saved weights. Treat all URLs as text and keep them out of the browser.

### 1.1 Summary of results

We trained a character CNN on URLs from 154,060 domains. The model reads up to 75 characters. Each filter examines five characters at a time. We kept epoch five because it had the highest validation average precision and chose the threshold by validation F1. On 34,963 held-out URLs the CNN missed 48 phishing cases and raised six false alarms. TF-IDF missed 52 and raised nine, although it ranked the examples slightly better overall. I would compare both models on later traffic before deployment.

### 1.2 Alert rates

The CNN detected 14,777 of 14,825 phishing URLs and correctly cleared 20,132 of 20,138 legitimate URLs. It raised 14,783 alerts. The false positive rate was 6 / 20,138, or 0.0298% of legitimate URLs. False alarms accounted for 6 / 34,963, or 0.0172% of all inputs.

At the same prevalence and error rates, 10,000 inputs would generate about 4,228 alerts, including 1.72 false alarms. The test set has a high phishing prevalence. For a different prevalence `p`, the expected false alarm count is `10,000 × (1 − p) × FPR`. A forecast per email assumes one checked URL per email.

## 2. Discussion points

### 2.1 Domain separation

A random row split could put different pages from the same domain into training and testing. A model could then recognise familiar domains. We used `GroupShuffleSplit` to assign exact `Domain` values to training, validation and test sets in proportions of 70%, 15% and 15%. All three pairwise intersections were empty. Related subdomains may still share patterns. A separate time split would help assess future traffic.

### 2.2 Formatting shortcuts

Every legitimate training URL began with HTTPS and contained `www.`. Among phishing URLs the corresponding shares were 48.80% and 41.09%. Neither feature establishes that a site is legitimate.

Format normalisation reduced validation average precision (AP) for the rebuilt TF-IDF pipeline from 0.999144 to 0.945385 on the same rows. The drop of 0.053760 indicates sensitivity to formatting. Several properties changed together, so the experiment cannot isolate a single cause.

### 2.3 Convolution and pooling

The word `planet` contains two complete five-character windows, `plane` and `lanet`. Five 32-dimensional embeddings give each filter 160 inputs per window. With 75 positions, each of the 128 filters produces 71 responses. ReLU and global max pooling retain one value per filter. Pooling discards the exact location and frequency of each match.

### 2.4 Model comparison

TF-IDF had higher test AP (0.999484 versus 0.999335). At the chosen thresholds, the CNN had higher F1 (0.998176 versus 0.997940), four fewer misses and three fewer false alarms. The margin is small. Compare both on later traffic and consider the cost of each type of error before deployment.

### 2.5 Limits of a text classifier

A sender can influence the text of a URL. The classifier cannot establish site ownership. All ten synthetic controls in Section 1.4 triggered alerts. The CNN disagreed with five assigned negative labels and missed none of the assigned positives. The controls do not establish a successful evasion. Further evaluation should measure false alarms across formats on independently labelled legitimate URLs.

## 3. Data preparation and training

The numbers below are execution counters. Each name is a cell ID in the notebook. Markdown cells explain the goals and assumptions.

### 3.1 Inputs

1. `cnn-setup` finds the project root from the manifest, imports the modules and sets seed 42, CPU execution and six threads. Changing the seed can affect initial weights and batch order.
2. `cnn-split` checks the CSV, indices and domains against the manifest. The three sets contain 165,452, 35,380 and 34,963 rows. The loader has already inverted the labels. A second inversion would reverse their meaning.
3. `cnn-length` finds a training median of 28 and a 95th percentile of 75 characters. Truncation affected 8,102 training rows. Shorter inputs lose more characters. Longer inputs cost more memory and time.
4. `cnn-vocab` builds the vocabulary from 71 training characters and two reserved indices. It encodes strings as integer matrices. Adding test characters would leak information into preprocessing.

### 3.2 Architecture and optimisation

5. `cnn-model` (A04) builds the network. Batch shapes progress from `[B, 75]` to `[B, 75, 32]`, `[B, 32, 75]`, `[B, 128, 71]`, `[B, 128]` and finally `[B]`. A wider kernel adds parameters and reduces the number of windows.
6. `cnn-optimizer` uses 94,426 legitimate and 71,026 phishing examples to compute a positive weight of 1.32946. Adam makes 647 updates per epoch with batches of 256. Smaller batches increase the update count.
7. `cnn-train` (A05) fits on training data and tracks validation AP. Epoch 5 reached 0.999222. Epochs 6 and 7 showed no improvement. Patience of one epoch would have stopped this run at epoch 6. A replay loads the saved history.
8. `cnn-checkpoint` saves the configuration and vocabulary with the weights, checks the file digest and reloads the network on the CPU. A mismatched configuration or checkpoint raises an error.
9. `cnn-curves` (A06) plots training loss and validation AP. Loss kept falling after AP peaked in epoch 5. Training loss alone would have selected a different checkpoint.

## 4. Evaluation

### 4.1 Thresholds and reproducibility

10. `cnn-threshold` chooses the highest threshold that maximises validation F1. The selected value was 0.17199677228927612, with F1 of 0.997643. Changing the threshold affects decisions and leaves ranking unchanged.
11. `cnn-reload` checks short, long, unknown-character, repeated and batched inputs before and after reloading. The maximum absolute score difference was zero. Active dropout could give different scores for identical inputs.
12. `cnn-baseline` loads the local pipeline, identifies the class 1 column, verifies the validation threshold and saves the scores. This fit uses 0.2039097249507904. The published reference threshold of 0.20078995823860168 belongs to a different fit.
13. `cnn-test` verifies test row IDs, thresholds and model checksums. It saves the first predictions under `private/` and reloads them on subsequent runs. A model change stops the comparison. Preserve the original cache.

### 4.2 Results and checks

14. `cnn-table` (A07) computes metrics for both models and the CNN confusion matrix from stored predictions. Rows are actual labels and columns are predicted labels in the order `[0, 1]`.
15. `cnn-errors` (A08) joins predictions to source rows by `row_id` and samples five errors of each type. The displayed URLs are inactive. The sampling seed affects the examples while the overall counts remain fixed.
16. `cnn-profile` compares lengths and scores across all four outcomes. All 54 errors were shorter than the input limit. The full error set supports this finding.
17. `cnn-inputs` checks CSV headers, uniqueness, the five positive and five negative labels, and five string properties. A missing row or a changed class balance fails validation.
18. `cnn-controls` (A09) scores the controls with the frozen network. The `fooled` field records disagreement between `alert` and `intent`. The five disagreements describe these ten inputs only. A different threshold would invalidate the comparison with stored decisions.

## 5. Key terms

- **URL** stands for Uniform Resource Locator. Its text is the model input. The domain defines the group used to split rows.
- **CNN** stands for convolutional neural network. Its one-dimensional convolution learns short character patterns with 128 filters.
- **Embedding** maps a character ID to 32 learned numbers. `PAD` uses ID 0 and `UNK` uses ID 1. Windows containing only padding cannot create a positive pooled response.
- **ReLU** sets negative responses to zero. **Global max pooling** retains the largest response per filter. **Dropout** randomly suppresses features with probability 0.3 during training.
- **Logit** is the raw output. The sigmoid maps it to a score between zero and one. A score of 0.8 needs independent calibration before it can be read as an 80% probability.
- **BCEWithLogitsLoss** combines the sigmoid and binary cross-entropy calculation. **Adam** adapts the optimisation step and starts here with a learning rate of 0.001.
- **TF-IDF** weights a fragment by its frequency in an input and its rarity across training documents. Logistic regression uses character fragments of length three to five. `C` controls inverse regularisation strength. Validation selected 10.
- **PR-AUC** is reported here as average precision, which weights precision by increases in recall using continuous scores. **F1** is the harmonic mean of precision and recall at a selected threshold.
- **TP** and **TN** count correct positive and negative decisions. **FP** counts false alarms and **FN** counts misses. Precision is `TP / (TP + FP)`, recall is `TP / (TP + FN)` and FPR is `FP / (FP + TN)`.

## 6. Notebook exercises

### 6.1 Kernel width

Run this in a separate cell after `cnn-model`. It leaves the trained weights untouched.

```python
demo = UrlCNN(V, kernel_size=7)
print(sum(p.numel() for p in demo.parameters()))
print(demo.conv(demo.embedding(X[:3]).transpose(1, 2)).shape)
```

Expect 31,265 parameters and shape `[3, 128, 69]`. The original count is `73 × 32 + 128 × (32 × 5 + 1) + 129 = 23,073`. The extra two positions add `128 × 32 × 2 = 8,192` parameters. The demonstration uses random weights, so tensor shapes alone say nothing about accuracy.

### 6.2 Input length

Compare the training truncation rates for 60 and 75 characters. Length changes the number of windows. The same convolutional weights apply at each position.

```python
for size in (60, 75):
    print(size, (lengths > size).sum(), (lengths > size).mean())
```

### 6.3 Early stopping

Use the saved history to find the first epoch without improvement under a patience of one. The expected result is epoch 6.

```python
best = -1.0
for row in h.itertuples():
    if row.val_ap <= best:
        print(row.epoch)
        break
    best = row.val_ap
```

### 6.4 Decision threshold

Compare the selected threshold with 0.5 on validation data only. A higher threshold cannot increase the number of alerts. F1 can move in either direction. Leave the model files unchanged.

```python
for t in (cnn_t, 0.5):
    print(summarize('url_cnn', val.y, sv, t))
```

## References

Prasad, A., and Chandra, S. (2024). PhiUSIIL Phishing URL Dataset. UCI Machine Learning Repository, dataset 967. CC BY 4.0.

Deep Learning in Cybersecurity. Assignment 2. Operation Night Shift. Course handout and the team’s executed notebook, Sections 1.3 and 1.4.
