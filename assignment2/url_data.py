"""PhiUSIIL 967 only. No URL from the CSV is dereferenced."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile
import urllib.request
from zipfile import ZipFile
import zlib

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "phiusiil"
MANIFEST = ROOT / "artifacts" / "url_split.json"
SOURCE = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
CSV = "PhiUSIIL_Phishing_URL_Dataset.csv"
DIGEST = "a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6"
SEED = 42
PARTS = ("train", "val", "test")


def download(data_dir=DATA):
    """Download the fixed UCI archive only, validate the CSV before saving."""
    dest = Path(data_dir) / CSV
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile() as archive:
        with urllib.request.urlopen(SOURCE, timeout=90) as response:
            raw = response.read(32_000_001)
            if len(raw) > 32_000_000:
                raise ValueError("Unexpected archive size")
            archive.write(raw)
        with ZipFile(archive) as zipped:
            if zipped.getinfo(CSV).file_size > 80_000_000:
                raise ValueError("Unexpected CSV size")
            content = zipped.read(CSV)
    if hashlib.sha256(content).hexdigest() != DIGEST:
        raise ValueError("UCI CSV differs from the agreed version. Check the release.")
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as output:
        output.write(content)
    os.replace(output.name, dest)
    return dest


def read_urls(data_dir=DATA):
    source = Path(data_dir) / CSV
    if not source.is_file():
        raise FileNotFoundError("Place the UCI 967 CSV in data/phiusiil or run python -m src.url_data --download")
    if hashlib.sha256(source.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("CSV checksum mismatch. Use the unmodified CSV from the UCI 967 ZIP.")
    data = pd.read_csv(source, usecols=["URL", "Domain", "label"], keep_default_na=False)
    if len(data) != 235795 or set(data.label.unique()) != {0, 1}:
        raise ValueError("Unexpected row count or labels")
    if data[["URL", "Domain"]].apply(lambda col: col.str.strip().eq("").any()).any():
        raise ValueError("Empty URL or domain")
    data.insert(0, "row_id", np.arange(len(data)))
    data["y"] = (1 - data.pop("label")).astype("int64")
    return data[["row_id", "URL", "Domain", "y"]]


def split_codes(data):
    """70/15/15 by domain. Map the second split back into original row order."""
    def grouped(frame, fraction):
        splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=SEED)
        return next(splitter.split(frame, groups=frame["Domain"]))

    train, pool = grouped(data, 0.30)
    val, test = grouped(data.iloc[pool], 0.50)
    codes = np.full(len(data), 255, dtype=np.uint8)
    for k, ids in enumerate((train, pool[val], pool[test])):
        codes[ids] = k
    return codes


def partition(data, codes):
    if codes.shape != (len(data),) or set(np.unique(codes)) != {0, 1, 2}:
        raise ValueError("Invalid split codes or missing rows")
    if data.groupby("Domain", sort=False).size().size != data.assign(code=codes).groupby(
        ["Domain", "code"], sort=False
    ).ngroups:
        raise ValueError("Domain leakage")
    return {name: data.iloc[np.flatnonzero(codes == k)].reset_index(drop=True)
            for k, name in enumerate(PARTS)}


def describe(splits):
    return {name: dict(rows=len(df), domains=int(df.Domain.nunique()),
                       phishing=int(df.y.sum()), legitimate=int((df.y == 0).sum()),
                       row_ids_sha256=hashlib.sha256(
                           df.row_id.to_numpy(dtype="<i8").tobytes()).hexdigest())
            for name, df in splits.items()}


def create_manifest():
    data = read_urls()
    codes = split_codes(data)
    splits = partition(data, codes)
    return dict(dataset="UCI 967 PhiUSIIL", source=SOURCE, csv_sha256=DIGEST,
                seed=SEED, method="GroupShuffleSplit on exact Domain, test_size=0.30 then 0.50",
                versions=dict(python=platform.python_version(), pandas=pd.__version__,
                              numpy=np.__version__, sklearn=sklearn.__version__),
                row_order="zero-based CSV data row, header excluded",
                encoding="base64(zlib(uint8)); 0=train 1=val 2=test",
                splits=describe(splits),
                codes=base64.b64encode(zlib.compress(codes.tobytes(), 9)).decode("ascii"))


def load_url_splits(data_dir=DATA):
    data = read_urls(data_dir)
    meta = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if meta["csv_sha256"] != DIGEST or meta["seed"] != SEED:
        raise ValueError("Unexpected manifest source or seed")
    codes = np.frombuffer(zlib.decompress(base64.b64decode(meta["codes"], validate=True)), dtype=np.uint8)
    splits = partition(data, codes)
    if describe(splits) != meta["splits"]:
        raise ValueError("Row IDs or class counts differ from the team manifest")
    return splits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Get UCI 967 only if missing")
    parser.add_argument("--verify", action="store_true", help="Also reproduce both splits independently")
    args = parser.parse_args()
    if args.download:
        download()
    ready = load_url_splits()
    print(pd.DataFrame(describe(ready)).T.drop(columns="row_ids_sha256").to_string())
    if args.verify:
        if create_manifest()["splits"] != describe(ready):
            raise SystemExit("Recomputed split differs. Check library versions.")
        print("Verified all row IDs, class counts and zero shared domains.")
