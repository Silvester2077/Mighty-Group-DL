# Run the handover · Assignment 2

## Replay in a fresh folder

Use the private Part 3 ZIP for a self-contained demonstration. Extract it and open a terminal in `assignment2/`. A public checkout intentionally omits models, control strings, sampled blocks, references and screenshots A16–A17. Keep the private ZIP outside any public working tree. All example URLs are offline strings. Do not open them.

Use a clean Windows x64 environment with CPython 3.13.14. Install dependencies before the defence. Every command after installation is offline.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe predict.py --input redteam_urls.csv --output redteam_scored.csv
.\.venv\Scripts\python.exe predict.py --input hdfs_20.csv --output hdfs_20_scored.csv
.\.venv\Scripts\python.exe 03_handover/check_handover.py
.\.venv\Scripts\python.exe -m jupyter lab 03_handover/part3_handover.ipynb
```

Run all cells. The notebook repeats both CLI calls and builds the forecasts and figure. The private notebook includes previews. The public notebook replaces only the private previews with a notice. For tables and the plot alone, run `python -m src.forecast` in the activated environment. It reads aggregate test metrics without loading models.

## Contract and provenance

- CSV input is UTF-8 with a header, exactly one of `url` or `events`, and no existing score or alert columns. Use whitespace between event IDs. Extra fields, leading zeroes, quotes, duplicate records and input order are preserved. Use distinct paths for input and output.
- The pre-existing predict.py from commit 590f219 calls score_urls or score_events. The frozen networks use CPU inference and sigmoid. The CLI appends score and alert using score >= threshold. The four thresholds in models/thresholds.json are those selected by maximum validation F1. The baseline objects accompany the networks for reproducibility. They are never deserialized by the CLI.
- The URL checkpoint and rebuilt TF-IDF came from the private handoff corresponding to d7f43bd. The baseline threshold is 0.2039097249507904. The separate 1.2 reference threshold 0.20078995823860168 does not apply. The GRU and count pipeline came from 99d0900. The team data exploration is in 09c7d3a. SHA-256 checks bind the delivered model files to the tested versions.
- The first run of `python -m src.handover` in the full private assembly checked both original prediction caches and six metric rows. It sampled 20 distinct test blocks in original split order using pandas sample with seed 42 and no label filter. It saved the selected IDs, original scores and file digests. Replay the packaged demo directly. Regeneration requires the complete Part 2 sources, HDFS CSVs and both original private caches, deliberately excluded from the demo ZIP.
- The nine checks cover model and threshold consistency, forecasts, row-level comparisons, CLI reload from a different working directory, malformed data, missing files, decision boundary, mixed inputs and brief length. The boundary unit test isolates the comparator. Every reported experiment uses actual trained models.
- For full training use the coursework repository. Place PhiUSIIL_Phishing_URL_Dataset.csv under data/phiusiil/ and the original Event_traces.csv, anomaly_label.csv and HDFS.log_templates.csv under data/hdfs/. Run Parts 1 and 2 in separate environments per CNN.md and PART2.md, then Part 3. Use requirements-cnn.txt for the reconstructed URL baseline (scikit-learn 1.9.0) and requirements-logs.txt for the count model (1.10.0). Keep original caches and never use test to revise thresholds.

## Live triage

Activate the environment. Save five instructor strings locally in live_inputs/urls.csv under the url header. For a fresh draw from all 22,500 test blocks, place the three HDFS CSVs locally as above, then use the following commands. The draw prints a seed for replay. If the instructor supplies blocks directly, skip the draw.

```powershell
python 03_handover/live_blocks.py
python predict.py --input live_inputs/urls.csv --output live_inputs/urls_scored.csv
python predict.py --input live_inputs/blocks.csv --output live_inputs/blocks_scored.csv
```

The three-block draw uses the original manifest. Only this optional draw needs HDFS files. Keep instructor files out of Git and submission archives. Consult 05_defence/part3_alikhan.md for interpretation and 04_report/part3_handover_en.md for the report.
