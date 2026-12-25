"""Score local CSVs with the frozen Assignment 2 detectors. No network access."""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent
ROUTES = {
    "url": ("url_cnn", "score_urls"),
    "events": ("log_rnn", "score_events"),
}


def probability(value, name):
    if isinstance(value, (bool, str)):
        raise ValueError(f"Expected a numeric {name}")
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return number


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if not header or any(not s.strip() for s in header) or len(header) != len(set(header)):
            raise ValueError("Missing or duplicate CSV column names")
        rows = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"CSV width mismatch near line {reader.line_num}")
            rows.append(row)
    if not rows:
        raise ValueError("CSV has no data rows")
    return header, rows


def load_scorer(model):
    name, fn = ROUTES[model]
    try:
        module = importlib.import_module("src." + name)
    except ModuleNotFoundError as err:
        if err.name in {"src", "src." + name}:
            raise FileNotFoundError(f"Missing detector module src/{name}.py") from err
        raise
    if not callable(getattr(module, fn, None)):
        raise ValueError(f"Missing {fn}(values, model_dir) in src/{name}.py")
    return getattr(module, fn)


def predict(input_path, output_path, model_dir=ROOT / "models"):
    src, dst, folder = map(Path, (input_path, output_path, model_dir))
    if src.resolve() == dst.resolve() or (dst.exists() and src.samefile(dst)):
        raise ValueError("Input and output must be different files")
    header, rows = read_csv(src)
    keys = set(header).intersection(ROUTES)
    if len(keys) != 1 or {"score", "alert"}.intersection(header):
        raise ValueError("Expected exactly one of url/events and no score/alert columns")
    field = keys.pop()
    index = header.index(field)
    values = [r[index] for r in rows]
    for i, value in enumerate(values, 2):
        if not value.strip():
            raise ValueError(f"Empty {field} in record {i}")
    name = ROUTES[field][0]
    config = json.loads((folder / "thresholds.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict) or name not in config:
        raise ValueError(f"Missing validation threshold for {name}")
    threshold = probability(config[name], "threshold")
    scores = list(load_scorer(field)(values, folder))
    if len(scores) != len(rows):
        raise ValueError("Detector output length does not match CSV")
    scores = [probability(s, f"score for record {i}") for i, s in enumerate(scores, 2)]
    dst.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                       dir=dst.parent, delete=False)
    try:
        with temp:
            writer = csv.writer(temp)
            writer.writerow(header + ["score", "alert"])
            for row, score in zip(rows, scores):
                writer.writerow(row + [score, int(score >= threshold)])
        os.replace(temp.name, dst)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    try:
        n = predict(args.input, args.output, args.model_dir)
    except (OSError, csv.Error, ImportError, ValueError, TypeError, RuntimeError) as err:
        parser.exit(2, f"Cannot score CSV: {err}\n")
    print(f"Scored {n} rows -> {args.output}")
