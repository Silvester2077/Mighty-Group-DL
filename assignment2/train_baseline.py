"""DLC A2 1.2. Train and compare using train and validation only."""
from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.url_data import DATA, ROOT, SEED, load_url_splits


def normalize_url(url):
    # Remove the scheme and a leading www only. Keep interior path characters.
    return re.sub(r"^(?:https?://)?(?:www\.)?", "", url.lower()).removesuffix("/")


def vectorizer():
    # Predeclared frequency floor and vocabulary cap bound RAM and model size.
    return TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False,
                           min_df=2, max_features=150_000, dtype=np.float32)


def select_threshold(y, scores):
    p, r, t = precision_recall_curve(y, scores)
    # The final sklearn PR point has no corresponding threshold.
    den = p[:-1] + r[:-1]
    f1 = np.divide(2 * p[:-1] * r[:-1], den, out=np.zeros_like(den), where=den > 0)
    i = np.flatnonzero(f1 == f1.max())[-1]
    return float(t[i]), float(f1[i])


def fit_candidates(train, val, candidates, normalized=False):
    v = vectorizer()
    tr, va = train.URL, val.URL
    if normalized:
        tr, va = tr.map(normalize_url), va.map(normalize_url)
    X, V = v.fit_transform(tr), v.transform(va)
    print(f"normalized={normalized}, shapes {X.shape} / {V.shape}", flush=True)
    best, rows = None, []
    for c in candidates:
        clf = LogisticRegression(C=c, class_weight="balanced", solver="lbfgs",
                                 max_iter=600, tol=1e-6, random_state=SEED)
        clf.fit(X, train.y)
        if int(clf.n_iter_.max()) >= clf.max_iter:
            raise RuntimeError("Logistic regression hit its iteration limit")
        scores = clf.predict_proba(V)[:, 1]
        ap = float(average_precision_score(val.y, scores))
        row = dict(format="normalized" if normalized else "raw", C=float(c),
                   val_pr_auc=ap, features=len(v.vocabulary_), iterations=int(clf.n_iter_[0]))
        rows.append(row)
        print(row, flush=True)
        if best is None or (ap, -c) > (best[0], -best[1]):
            best = (ap, c, clf, scores)
    ap, c, clf, scores = best
    return Pipeline([("tfidf", v), ("lr", clf)]), scores, rows


def run(data_dir=DATA, output_root=ROOT):
    start = time.monotonic()
    splits = load_url_splits(data_dir)
    train, val = splits["train"], splits["val"]
    del splits
    target = Path(output_root)
    out, models = target / "artifacts", target / "models"
    for folder in (out, models):
        folder.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        model, scores, rows = fit_candidates(train, val, (0.1, 1, 10))
        c = model.named_steps["lr"].C
        ap = float(average_precision_score(val.y, scores))
        threshold, f1 = select_threshold(val.y, scores)
        path = models / "url_baseline.joblib"
        joblib.dump(model, path, compress=("zlib", 5))
        del model
        gc.collect()
        check = joblib.load(path).predict_proba(val.URL)[:, 1]
        np.testing.assert_allclose(check, scores, rtol=0, atol=1e-10)
        if not np.array_equal(check >= threshold, scores >= threshold):
            raise RuntimeError("Serialization changed decisions")
        del check
        gc.collect()
        _, _, fmt = fit_candidates(train, val, (c,), normalized=True)
    delta = fmt[0]["val_pr_auc"] - ap
    result = dict(selected_C=c, val_pr_auc=ap, threshold=threshold, val_f1=f1,
                  normalized_val_pr_auc=fmt[0]["val_pr_auc"], delta_pr_auc=delta,
                  model_bytes=path.stat().st_size, reload_verified=True,
                  samples_train=len(train), samples_val=len(val), test_scored=False)
    pd.DataFrame(rows + fmt).to_csv(out / "baseline_search.csv", index=False)
    for filename, obj in (("thresholds_1.json", {"url_baseline": threshold}),
                          ("baseline_summary.json", result)):
        (out / filename).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n",
                                    encoding="utf-8")
    print(f"Elapsed {time.monotonic()-start:.1f} s", flush=True)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.data_dir, args.output_root)
