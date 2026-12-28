# Part 3 · The handover

## 3.1 Prediction tool

The offline CLI routes each CSV to the URL CNN or HDFS GRU and appends a sigmoid score and a binary alert. It uses each saved vocabulary, length policy and maximum-F1 validation threshold. The decision rule is score ≥ threshold. We retained all input columns, duplicates and row order. All 30 decisions matched the saved references, with maximum absolute score error below 0.000001 (Appendix A, A16–A17). All ten URL controls triggered alerts. The 20 test blocks sampled without replacement using seed 42 happened to be normal and produced no alerts. Neither demonstration estimates prevalence.

## 3.2 Forecast

**Table 3. Expected outcomes per 10,000 inputs at each test population’s observed class mix.** Average precision (AP) estimates PR-AUC.

| Detector and population | N | TP | FP | Expected AP | All alerts | False alerts |
|---|---:|---:|---:|---:|---:|---:|
| CNN, held-out domains | 34,963 | 14,777 | 6 | 0.999335 | 4,228.18 | 1.72 |
| GRU, new blocks with test mix | 22,500 | 659 | 13 | 0.984647 | 298.67 | 5.78 |
| GRU, unseen sequences only | 850 | 194 | 11 | 0.949718 | 2,411.76 | 129.41 |

Figure 3 compares both detectors with their baselines (artifacts/forecast.png). We scaled (TP + FP) / N for alerts and FP / N for false alerts. The unseen rows form a subset of the HDFS test set. Their 22.82% anomaly rate exceeds the overall 2.93%, so these scenarios are alternatives.

**Why might real traffic score worse?** A correct split prevents shared identifiers but cannot prevent shifts in formatting, event patterns and class frequencies. Normalization reduced URL baseline validation AP by about 0.054. New mail may lack the formatting cues used during training. If phishing prevalence drops from 42.40% to 1% with stable recall and FPR, the CNN would produce about 103 alerts and 2.95 false alerts per 10,000 emails with one URL each. AP can change too. For HDFS, 11 of 13 false alarms occurred on just 850 novel sequences. Software upgrades could increase their share.

## CISO brief

Pilot the URL CNN alongside TF-IDF before enabling automatic blocking. On held-out domains, the CNN missed 48 phishing URLs and raised six false alarms, compared with 52 misses and nine false alarms for TF-IDF. Assuming one URL per email and the test mix, expect about 1.72 false alarms per 10,000 emails. At 1% phishing prevalence, the estimate rises to 2.95 if error rates hold. All ten synthetic controls triggered alerts, including five assigned benign examples. This limits confidence in unfamiliar URL formats.

Deploy the HDFS GRU for analyst review. It detected all 659 test anomalies with 13 false alarms, compared with 31 for event counts. During a two-week pilot, label a sample of alerts and non-alerts, tracking unfamiliar domains and new log sequences separately.
