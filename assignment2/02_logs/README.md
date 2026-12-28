[← Phishing](../01_phishing/README.md) · [Assignment 2](../README.md) · [Handover →](../03_handover/README.md)

# 2. Anomaly detection in HDFS logs

**3 of 10 implementation marks.** Submit the executed `02_logs/part2_logs.ipynb`, two fitted models, results on unseen sequences, an event order experiment and explanations for three blocks.

The Hadoop Distributed File System (HDFS) records a sequence of operations for each storage block. Each label describes a whole block. A single event may occur in both normal and faulty blocks. The experiment tests whether event order helps detect faults beyond event counts alone.

Table 1. Illustrative event sequences with identical counts.

| Block | Sequence | E5 count | E11 count | E22 count |
| --- | --- | ---: | ---: | ---: |
| A | `E5 E22 E5 E11` | 2 | 1 | 1 |
| B | `E11 E5 E22 E5` | 2 | 1 | 1 |

The count model receives identical inputs for A and B. A recurrent network can assign different scores because it processes events in order. Section 2.3 tests whether the trained model uses this information. Use the HDFS files for the actual event meanings and labels.

<a name="split"></a>

## 2.1 Sampling and block separation

1. Read the [source tables](../00_setup/README.md). Check `BlockId` uniqueness in both tables and count unmatched IDs before joining. Investigate missing values, duplicates and label conflicts to prevent row multiplication.
2. Join events and labels one-to-one on `BlockId`. Parse `Features` as an ordered list of event IDs in the actual CSV format. Treat the contents as data and preserve repeated events. Map `Normal` to 0 and `Anomaly` to 1.
3. Sample **150,000 unique blocks** without replacement, stratified by label with `random_state=42`. Stratification keeps the class proportions close to those in the source.
4. Report class counts and shares, median, 95th percentile and maximum sequence length in events per block, and the number of distinct event IDs.
5. Split by `BlockId` with label stratification and seed 42. One approach is to reserve 30% and split that portion equally. Report sizes and class counts. Verify zero pairwise ID overlap and complete coverage.

Table 2. Target split sizes.

| Split | Share | Blocks |
| --- | ---: | ---: |
| Training | 70% | 105,000 |
| Validation | 15% | 22,500 |
| Test | 15% | 22,500 |
| **Total** | **100%** | **150,000** |

### 2.1.1 Seen and unseen sequences

Retain repeated sequences from distinct blocks. Assign each test block to a group **before truncation, padding, rare-event replacement or shuffling**.

- `seen` means that the complete ordered event tuple occurs at least once in training.
- `unseen` means that the complete tuple is absent from training.
- Count blocks, including repeats. Verify that `seen + unseen` equals the test size and report positive and negative counts for both groups.

Length, sets of events and counts alone cannot establish sequence identity. Save the `unseen` mask by block ID and apply it to both models.

## 2.2 Count baseline

Build an event vocabulary on training data and represent each block by its full event count vector. Define a consistent rule for unknown events, such as a separate counter. Fit logistic regression with `class_weight="balanced"`. Use `BlockId` only for joins and split checks. Select the threshold on validation data. Save the threshold, vocabulary and column order with the classifier.

## 2.3 Recurrent network

Choose one GRU or LSTM before testing. A GRU has one state variable and is the suggested starting point. A second network is optional and carries no additional marks.

Table 3. Recurrent model configuration.

| Stage | Specification |
| --- | --- |
| Encoding | Training event vocabulary with `0 = PAD` and `1 = UNK` |
| Length | Justify `L` from training lengths and report the fraction of affected blocks |
| Embedding | `Embedding(E, 16, padding_idx=0)` with both reserved IDs included in E |
| Packing | Use [pack_padded_sequence](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pack_padded_sequence.html) with actual lengths after truncation, `batch_first=True` and `enforce_sorted=False`. Keep the length tensor on CPU |
| Network | One unidirectional GRU or LSTM layer with input size 16 and hidden size 64 |
| Output | Pass the final hidden state `h_n[-1]` to `Linear(64, 1)`. For an LSTM, extract `h_n` from the state pair |
| Training | Use the [shared settings](../00_setup/README.md), a block-specific positive weight, learning curves and a parameter count |

One option is to keep the first `L` events. If the training maximum is practical, use it and still define how to handle longer inputs at inference. Windows of length `L` are also acceptable if all windows of a block stay in its split. Define how to aggregate window scores before testing. Compute every metric at block level.

Padding can update the hidden state after the last real event in a short sequence. Packing lets the network return the state at the actual end of each sequence. Detect and report empty sequences explicitly.

### 2.3.1 Original test evaluation

Score both models once on the original test set. Use those predictions to compute the `unseen` results separately. Each row needs the number of blocks, anomaly count, threshold, PR-AUC, F1 and FPR.

Table 4. Required comparisons.

| Model | Subset | Threshold |
| --- | --- | --- |
| Event counts and logistic regression | All | Selected on validation data |
| GRU or LSTM | All | Selected on validation data |
| Event counts and logistic regression | Unseen | Same baseline threshold |
| GRU or LSTM | Unseen | Same neural threshold |

### 2.3.2 Event order experiment

1. Copy each test sequence. If truncating, retain the same first `L` events that the network saw. Shuffle real events within that portion using seed 42 and add padding afterwards. Preserve event counts and length. For windows, shuffle within the fixed windows and describe the limitation.
2. Verify that every block retains its counts and that events never move between blocks. Report how many sequences changed order.
3. Score the shuffled sequences with the frozen network. Report original PR-AUC, shuffled PR-AUC and `Δ = PR-AUC_shuffled − PR-AUC_original`.
4. Explain the sign and magnitude of the change. A large drop supports the use of event order. A small change may reflect short or repetitive sequences and cannot establish complete insensitivity to order.

## 2.4 Interpretation of three blocks

Select **two detected anomalies** and **one missed anomaly** from the original neural test run. For each, show `BlockId`, true label, score, threshold, decision and the ordered events with template text.

In two or three sentences per block, describe which events or repetitions appear unusual or resemble normal operation. Identify what the model saw after truncation and distinguish observations from possible explanations. If a required error type is absent, show the confusion matrix and explain the limitation while retaining the original threshold.

## 2.5 Completion checks

- [ ] Verify exactly 150,000 unique blocks and complete row coverage after joining and splitting.
- [ ] Report lengths, class counts and seen and unseen group sizes.
- [ ] Save and reload both models, vocabularies, length rules and thresholds.
- [ ] Check all four evaluation rows, the order experiment and three interpretations against the event text.
- [ ] Capture screenshots and prepare answers to [defence questions 6–8](../05_defence/README.md#questions).
