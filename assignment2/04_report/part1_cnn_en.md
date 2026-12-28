# Character-level CNN for phishing URL detection

Deep Learning in Cybersecurity · Assignment 2 · 27 December 2026

## 1.3 Model selection and test results

The training set contained 165,452 URLs from 154,060 domains [1]. We kept the first 75 characters, the training 95th percentile, and padded shorter strings on the right. This cut 8,102 training URLs (4.90%). The vocabulary had 71 characters plus padding and unknown indices.

Each of 128 filters reads five adjacent character embeddings. Global max pooling retains each filter’s strongest response but loses its position and frequency. The CNN had 23,073 parameters. We used Adam with a learning rate of 0.001, batches of 256 and weighted binary cross-entropy. The positive weight was 94,426 divided by 71,026. Validation average precision peaked at 0.999222 in epoch 5. Training stopped after epoch 7 (Appendix A, A04–A06).

Table 1. Test results on 34,963 URLs from unseen domains. PR-AUC uses average precision.

| Model | Threshold | PR-AUC | F1 | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF | 0.203910 | 0.999484 | 0.997940 | 0.999391 | 0.996492 | 0.000447 |
| CNN | 0.171997 | 0.999335 | 0.998176 | 0.999594 | 0.996762 | 0.000298 |

We rebuilt TF-IDF with the shared script and used each model’s highest threshold that maximized validation F1. TF-IDF ranked URLs slightly better. The CNN had 48 misses and 6 false alarms, compared with 52 and 9 for TF-IDF (A07). A pilot on later traffic could test whether this seven-error advantage persists.

The five sampled misses were 22–34 characters long, and the five false alarms were 23–31 (A08). None of the 54 errors involved truncation. The median score among misses was 0.0024, far below the decision threshold.

## 1.4 Red-team results and limitations

The CNN flagged all ten controls across five string properties, missing zero of five assigned positives and flagging all five assigned negatives (A09). These synthetic labels establish neither the five required evasions nor five verified false alarms. Senders can influence URL formatting, so we recommend adding verified benign URLs from diverse domains to future training and measuring false alarms by format on a separate sample.

## References

[1] Prasad, A., and Chandra, S. (2024). PhiUSIIL Phishing URL Dataset. UCI Machine Learning Repository, dataset 967. CC BY 4.0. We inverted the labels and grouped rows by domain.
