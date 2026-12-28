[← Report and archive](../04_report/README.md) · [Assignment 2](../README.md) · [CNN defence notes](role2_en.md)

# 5. Individual defence

**10 of 25 marks.** Each student has about eight minutes on their own laptop with the project notebooks open. The defence is in English. The brief specifies a 30% penalty for using another language. The instructor may also reduce implementation marks if a student cannot explain the team’s code or results.

## 5.1 Project summary

The project tests whether URL text can reveal suspicious links and whether server events can reveal faults. The URL evaluation uses unseen domains. The log evaluation separately examines event sequences absent from training. The forecast translates measured error rates into an expected workload for a security analyst.

A short introduction for rehearsal after completing both tasks follows.

> We built two detectors for a security team. The first looks for short patterns in the characters of a URL. The second reads the events of a storage block in order. We compared each detector with a simpler model, chose the thresholds on validation data and tested on held-out examples. Our script reports a score and an alert for each input.

Follow this introduction with the most important measured result for each task. Use figures from the team’s own run.

## 5.2 Demonstration plan

The brief suggests about three minutes for live inference. The other timings below are rehearsal estimates.

Table 1. Suggested eight-minute rehearsal.

| Time | Activity | Evidence |
| --- | --- | --- |
| 0–3 min | Receive five new URLs and select three random blocks from the local test set | Run `predict.py` and explain all eight scores. For one URL, predict how a specified change will affect the score before checking it offline |
| 3–4 min | Compare the output with the forecast | Show the recorded forecast and explain what eight observations can establish |
| 4–6 min | Answer questions about any section | Find the relevant notebook cells and explain specific numbers |
| 6–8 min | Make a small code change | Run the relevant cell and explain the effect |

### 5.2.1 Interpreting an output row

1. Identify the original input and what the model saw after preprocessing.
2. Read the exact `score` and saved `threshold` for the selected model.
3. Apply `score >= threshold` to explain the decision.
4. Identify observable characters or events that might matter. Distinguish a hypothesis from a demonstrated cause.
5. With a known label, classify the outcome as TP, FP, TN or FN. With no label, describe the model’s decision only.

For example, a score of 0.61 exceeds a threshold of 0.58 and triggers an alert. Its correctness remains unknown until the true label is available. Eight unlabelled inputs cannot establish PR-AUC or the number of false alarms per 10,000. The instructor retains the labels for hidden cases.

<a name="questions"></a>

## 5.3 Report and defence questions

Table 2. Evidence for the nine discussion questions.

| No. | Question | Evidence to prepare |
| --- | --- | --- |
| 1 | Why split by domain? | Show all three zero intersections and explain how similar pages could encourage domain memorisation |
| 2 | What shortcut did you find? | Name the feature, quantify its frequency in both classes and compare PR-AUC before and after normalisation |
| 3 | What do a width-five kernel and global max pooling do? | Trace five adjacent characters and explain how each filter’s strongest response is retained |
| 4 | Is the CNN worth using over TF-IDF? | Compare PR-AUC, F1, misses, false alarms and costs. Justify the choice with measured results |
| 5 | Could someone control the feature behind your errors? | Use the offline controls to explain the detector’s reliance on input formatting and the limits of those observations |
| 6 | Why keep repeated event sequences and report unseen ones? | Explain how different blocks can share a history. Report repeat counts and the performance gap on new sequences |
| 7 | Does the recurrent network use event order? | Give original and shuffled PR-AUC and the change after confirming identical event counts |
| 8 | What happens without packing? | Explain how padded steps can change the final hidden state of a short sequence |
| 9 | Why could real traffic be harder? | Discuss changes in prevalence, domains, URL formats and event patterns. Relate the limitations to the forecast and analyst response |

## 5.4 Glossary

Table 3. Terms used in the demonstration.

| Term | Meaning |
| --- | --- |
| SOC — Security Operations Centre | Team that receives and investigates security alerts |
| CISO — Chief Information Security Officer | Executive who needs a deployment recommendation and expected alert volume |
| Baseline | Simpler model used for comparison |
| TF-IDF — Term Frequency–Inverse Document Frequency | Weights a fragment by its frequency in a string and its rarity in the training corpus |
| CNN — Convolutional Neural Network | Learns filters for adjacent characters |
| HDFS — Hadoop Distributed File System | Storage system that records events for data blocks |
| RNN — Recurrent Neural Network | Processes a sequence while passing state between steps |
| GRU — Gated Recurrent Unit | Recurrent unit that controls state updates |
| LSTM — Long Short-Term Memory | Recurrent unit with a separate memory cell |
| Padding and packing | Padding extends sequences to a common length. Packing limits recurrent computation to real steps |
| Epoch and patience | One pass over training data and the number of consecutive epochs without improvement allowed before stopping |
| Threshold | Decision boundary. Equality triggers an alert under the chosen rule |
| PR-AUC, F1 and FPR | Ranking quality, the harmonic mean of precision and recall, and the false alarm rate among ordinary inputs. See [metric definitions](../00_setup/README.md) |

<a name="rehearsal"></a>

## 5.5 Independent rehearsal

- [ ] Open the three notebooks, final report, threshold table and a terminal in the correct directory.
- [ ] Select three random blocks from the full local test split using the manifest and prepare `BlockId,events`. Draw from the full test set beyond the 20 saved demonstration rows.
- [ ] Run both commands with new output filenames. Explain each row and preserve the initial output before the requested URL comparison.
- [ ] Compare alert volume with the forecast. Distinguish alerts from confirmed errors and explain label limitations.
- [ ] Locate the kernel size, L, recurrent cell type and patience in the code. Change one parameter in a separate copy and rerun the relevant cell.
- [ ] Explain why an architecture change can invalidate saved weights. Patience affects training. A randomly initialised model cannot establish final performance.
- [ ] Restore the original configuration and verify saved weights, thresholds and tables. Rehearse the full demonstration in English within eight minutes.
