# Part 2 · The silent cluster

## 2.1 Data and split (A10)

We joined 575,061 HDFS blocks by BlockId and drew a stratified sample of 150,000 with seed 42. Of these, 4,392 (2.928%) were anomalous. The 27 event IDs formed traces of median length 19, 95th percentile 28 and maximum 277. The stratified train, validation and test splits contained 105,000, 22,500 and 22,500 distinct blocks with zero shared IDs. Different blocks can follow the same workflow, so removing repeated traces would distort their frequency. Of 22,500 test traces, 21,650 matched a training sequence exactly and 850 were unseen. We report both groups together and the unseen subset separately to assess generalization beyond familiar workflows.

## 2.2–2.3 Models and results (A11–A14)

The baseline used balanced logistic regression on full event counts. The GRU used a training vocabulary of 26 IDs plus padding and unknown tokens, 16-dimensional embeddings, one 64-unit recurrent layer and a linear output (16,257 parameters). The training maximum L = 277 preserved every sampled trace. Packing stops recurrence at the last actual event. Otherwise padding can change the final hidden state. We trained with weighted binary cross-entropy (101,926 / 3,074), Adam at 0.001, batch size 256 and patience two. Validation average precision peaked at 0.994432 in epoch 8 of 10 (Figure 2, A12). Maximum validation F1 selected thresholds of 0.801912 for counts and 0.907974 for the GRU.

**Table 2. Frozen test results.** PR-AUC uses average precision. FPR is the fraction of normal blocks flagged.

| Model | Subset | N | PR-AUC | F1 | FPR | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|
| Counts | All | 22,500 | 0.955111 | 0.977020 | 0.1419% | 31 | 0 |
| GRU | All | 22,500 | 0.984647 | 0.990233 | 0.0595% | 13 | 0 |
| Counts | Unseen | 850 | 0.859748 | 0.941748 | 3.6585% | 24 | 0 |
| GRU | Unseen | 850 | 0.949718 | 0.972431 | 1.6768% | 11 | 0 |

Both detected all 659 test anomalies. The GRU produced 18 fewer false alarms, but 11 of its 13 false alarms came from unseen traces. The unseen subset contained 194 anomalies (22.82%), so prevalence also affects the AP comparison. With counts held constant, shuffling events inside every test block reduced GRU AP from 0.984647 to 0.068352 (change −0.916295). This supports strong dependence on order. Random permutations can create implausible workflows, so the drop does not predict performance on future incidents.

## 2.4 Block evidence (A15a–c)

- **Test TP, blk_4779352171466067852, score 0.998736.** Three deletions are followed by E20, an unexpected deletion error with missing block metadata. This suggests a cleanup inconsistency, though the trace cannot establish the cause.
- **Test TP, blk_-4723659136747464446, score 0.999737.** Two receive starts follow allocation and the trace ends in a write exception (E7). There is no receipt or storage acknowledgement, consistent with an interrupted write.
- **Validation FN, blk_-7593397182065239850, score 0.010144.** The test matrix contained zero misses, so we show a real validation miss at the same threshold. E27 reports a redundant storage request and three E4 exceptions are interspersed with successful service. The regular invalidation and deletion suffix could obscure earlier problems in a final-state model, but this is a hypothesis.

Full ordered template text appears in A15a–c. Data source: [Loghub HDFS_v1, Zenodo record 8196385](https://zenodo.org/records/8196385).
