# Assignment 2 — URL data handoff

The CNN and the URL baseline share the same domain split from `dlc-assignment-2`. The HDFS work can proceed independently. Run the following commands inside `assignment2/`.

## 1. Data verification

Use a separate Python 3.13 environment. If the packages are already installed, start with the second command.

```bash
python -m pip install -r requirements-url.txt
python -m src.url_data --download --verify
```

The loader downloads the [official UCI 967 archive](https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip) and checks the SHA-256 digest of the CSV. If Python cannot reach UCI, extract `PhiUSIIL_Phishing_URL_Dataset.csv` into `data/phiusiil/` and run the command without `--download`. Preserve the original bytes. Resaving the file in Excel can change the digest. Treat every URL as plain text.

Table 1. URL split by domain and class.

| Split | Rows | Domains | Phishing (1) | Legitimate (0) |
| --- | ---: | ---: | ---: | ---: |
| train | 165452 | 154060 | 71026 | 94426 |
| val | 35380 | 33013 | 15094 | 20286 |
| test | 34963 | 33013 | 14825 | 20138 |

All three pairwise domain intersections are empty. The target proportions apply to domains. The [manifest](artifacts/url_split.json) stores the split assignment for each of the 235,795 rows in source order, together with checksums. The loader validates the CSV before applying the saved indices. The `--verify` flag independently repeats `GroupShuffleSplit` with seed 42.

## 2. CNN notebook setup

```python
from pathlib import Path
import sys
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "artifacts/url_split.json").is_file())
sys.path.insert(0, str(ROOT))
from src.url_data import load_url_splits
splits = load_url_splits(ROOT / "data" / "phiusiil")
train, val, test = (splits[k] for k in ("train", "val", "test"))
print(train.shape, val.shape, test.shape)
```

The columns are `row_id, URL, Domain, y`. The loader has already inverted the label. Choose the vocabulary and input length from training data. Role 2 evaluates both URL models once on the test split after selecting both thresholds on validation data. Keep real URLs, raw data, instructor cases and fitted models out of Git.

## References

[A. Prasad and S. Chandra, UCI 967 (2024)](https://archive.ics.uci.edu/dataset/967/phiusil%2Bphishing%2Burl%2Bdataset), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The loader selects three columns, reverses the label encoding and adds row IDs and split assignments. The original data preparation code and guide were developed with ChatGPT/Codex assistance. The written brief requests this information in Appendix B.

**Role 1 completed analysis:** [executed notebook, class comparison, proof screenshots and report](ROLE1_COMPLETE.md).
