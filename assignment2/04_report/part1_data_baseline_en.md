# Part 1.1–1.2 — URL exploration and baseline
**Assignment 2: Operation Night Shift | Role 1 — Nikita Yurin**

## Data and shortcut
The SHA-256-verified PhiUSIIL dataset [1] contains 235,795 URLs and 220,086 distinct domain strings. We retained URL, Domain and the source label, then inverted the label: 1 denotes phishing and 0 legitimate (A01a). No URL was opened or resolved.

| Class | URLs | Share | Median length | P95 length | Starts with https:// | Contains www. |
|---|---:|---:|---:|---:|---:|---:|
| Legitimate | 134,850 | 57.19% | 27 | 36 | 100.00% | 100.00% |
| Phishing | 100,945 | 42.81% | 34 | 99 | 48.74% | 41.45% |

Figure 1 (artifacts/url_class_length_hist.png, A01c) compares proportions within each class using identical logarithmic bins. The legitimate URLs are shorter and more tightly distributed. The presence of www. shows a large difference between classes (58.55 percentage points overall; 58.92 points on training alone, A01b/A01d). This is a dataset-specific shortcut: URL formatting is not proof that a destination is safe or malicious. Differences in source collection/formatting are a plausible explanation, not an independently verified cause.

## Domain split and baseline
GroupShuffleSplit (seed 42) uses Domain as the grouping key. The three splits contain 165,452 training, 35,380 validation and 34,963 test URLs. All three pairwise domain intersections are zero; all row IDs are covered exactly once (A02). A random per-URL split could expose the model to the same domain in different subsets. We independently reproduced the group assignments and matched each row-index digest.

The character TF-IDF vocabulary (3–5 character n-grams, min_df=2, maximum 150,000 features) was fitted only on training URLs. The cap was fixed to control memory and model size. Logistic regression used balanced class weights. Selection on validation yielded:

| Model input | C | Validation PR-AUC (average precision) |
|---|---:|---:|
| Original | 0.1 | 0.998401834 |
| Original | 1 | 0.998886695 |
| Original | 10 | 0.999142630 |
| Normalized | 10 | 0.945399011 |

The reference model's best C is 10, validation F1 is 0.997311025 and the exact validation threshold is 0.20078995823860168. Lowercase/scheme/leading-www/trailing-slash normalization reduces validation AP by 0.053743619 (5.37 percentage points), supporting the concern about superficial formatting. The normalized model is diagnostic only; it was not chosen for held-out scoring. A fresh replay matched the reference training results and verified the serialized model, without evaluating the test data (A03a/A03b). The reference model occupies 1,842,795 bytes. Role 2 performed the team held-out comparison with their separately reconstructed baseline and matching threshold; its test metrics must not be paired with the original reference threshold.

## Appendix A evidence mapping
- A01a, A01b, A01c and A01d: loaded data and class counts, format statistics, class histogram, train-only shortcut confirmation.
- A02: independent split, full row coverage and all domain overlaps.
- A03a, A03b: actual training replay, parameter selection, serialization and normalization comparison.
All screenshots in `04_report/screenshots/` were rendered from the executed notebook cells, including execution counts and outputs.

[1] A. Prasad and S. Chandra (2024), PhiUSIIL Phishing URL Dataset, UCI Machine Learning Repository, dataset 967, CC BY 4.0.
[2] Deep Learning in Cybersecurity, Assignment 2: Operation Night Shift, course handout.

AI disclosure (Appendix B): ChatGPT/Codex assisted in implementing the shared data loader, baseline, exploration, reproducibility checks, notebook and report material. The team must review and disclose actual contributions and cite the corresponding Git commit(s). No personal review or independent student execution is claimed here.
