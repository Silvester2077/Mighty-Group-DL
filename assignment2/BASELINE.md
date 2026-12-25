# URL baseline • handoff to the CNN author

Run from `assignment2/` in the team branch. For the split see [URL_START.md](URL_START.md). The UCI CSV stays local. The fitted model travels separately from Git. You can also reconstruct it from the published code.

```bash
python -m pip install -r requirements-url.txt
python -m src.url_data --download --verify
python train_baseline.py
```

Python 3.13.14 was used. With the verified ZIP from the data owner, extract its `models/` and `artifacts/` into `assignment2/` and skip training. Never load pickle/joblib files from untrusted sources.

## Contract for Part 1.3

- `models/url_baseline.joblib` is an sklearn Pipeline containing the original TF-IDF and a balanced LogisticRegression. Call `pipeline.predict_proba(frame["URL"])[:, 1]` on original strings. Class 1 is phishing. Do not normalize the input again.
- `artifacts/thresholds_1.json` holds `url_baseline`. Compare scores with `>=` at full precision. If you retrain, keep the newly generated threshold with that specific model. Keep local experiments separate from the published reference.
- `artifacts/baseline_search.csv` lists the three validation candidates and one diagnostic run on normalized strings. `artifacts/baseline_summary.json` contains the selected settings and validation results. No test predictions were computed for this handoff.
- Role 2 owns the **one** final comparison after CNN settings are frozen. Return `artifacts/url_metrics.csv` with rows `url_baseline,all` and `url_cnn,all`. Role 3 returns `artifacts/log_metrics.csv` with `log_baseline` and `log_rnn` for both `all` and `unseen`. Use the following columns.

```text
model,subset,n,threshold,pr_auc,f1,precision,recall,fpr,tn,fp,fn,tp
```

## Interfaces needed for the joint run

| Owner | Module | Return | Validation threshold keys |
| --- | --- | --- | --- |
| 2 | `src/url_cnn.py` with `score_urls(values, model_dir)` | One score in [0,1] per URL string | `artifacts/thresholds_2.json` with `url_cnn` |
| 3 | `src/log_rnn.py` with `score_events(values, model_dir)` | One score per space-separated event sequence | `artifacts/thresholds_3.json` with `log_baseline` and `log_rnn` |

Use a list of strings and a pathlib.Path. Preserve input order and duplicates. Return continuous scores, without applying thresholds. Role 1 combines the four thresholds. Supply the 10 manually prepared URL rows and 20 sampled HDFS test rows privately, alongside `private/url_reference.csv` and `private/log_reference.csv` containing the same identifiers in order (url or BlockId) plus score and alert. Keep all weights and real example files out of public Git.

AI disclosure for Appendix B — ChatGPT/Codex helped prepare the data loader, training pipeline, integration code, validation analysis and documentation. The team must document checks and its own contributions.
