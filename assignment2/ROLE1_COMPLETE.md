# Role 1 handoff — Parts 1.1 and 1.2 complete
The original team dataset manifest, baseline source, reference metrics, threshold and CLI remain unchanged. The seven-cell executed `01_phishing/part1_data_baseline.ipynb` provides every requested 1.1/1.2 result and evidence A01a–d, A02, A03a–b. It is a component of the final `part1_phishing.ipynb` (combine with Role 2's CNN notebook after the team handoff). Do not duplicate or rerun the held-out comparison when merging.

- [English report contribution](04_report/part1_data_baseline_en.md)
- [Executed notebook](01_phishing/part1_data_baseline.ipynb)
- [Class statistics](artifacts/url_class_statistics.csv)
- [Training-only class statistics](artifacts/url_train_class_statistics.csv)
- [Class histogram](artifacts/url_class_length_hist.png)
- [Appendix A screenshots](04_report/screenshots)
- [Reference baseline and integration contract](BASELINE.md)

## Reproduce
Use CPython 3.13.14 and the pinned `requirements-url.txt` plus `requirements-role1-notebook.txt`. From `assignment2/`: `python -m src.url_data --download --verify`. Obtain the trusted original baseline package from Role 1; place its reference model at `models/url_baseline.joblib`, matching original `artifacts/baseline_summary.json`. Execute the notebook; its independent train/validation replay writes into ignored `private/role1_replay/`. Never open specimen URLs.

Role 2's CNN comparison used a separately rebuilt baseline, with a different threshold. Preserve its matched files for the final CLI/report. Keep the original Role 1 reference package separate when replaying this notebook; if both baselines are retained in the final archive, use distinct checkpoint names and explicitly select the matching original reference in this component. Do not replace any of Role 2's fitted artifacts.

## Remaining team integration
Role 1 owns the final `predict.py` acceptance, joint forecasts, CISO brief, report assembly and defense materials. The CLI skeleton already exists. Completing Part 3 requires Role 2's private CNN checkpoint/config/threshold/controls/cache and Role 3's HDFS checkpoints, threshold configuration, test outputs and explanation. These are not falsely marked complete.
