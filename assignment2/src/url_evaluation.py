"""Evaluation helpers for the URL notebook. All inputs stay local."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix

from .url_cnn import score_urls


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def summarize(name, y, scores, threshold):
    """Undefined metrics are stored as NaN and rendered as N/A by the notebook."""
    def ratio(n, d):
        return float(n / d) if d else np.nan

    scores = np.asarray(scores, dtype=np.float64)
    if not np.all((0 <= scores) & (scores <= 1)):
        raise ValueError('Invalid scores')
    tn, fp, fn, tp = confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel()
    quality = average_precision_score(y, scores) if len(set(y)) == 2 else np.nan
    return dict(model=name, subset='all', n=len(y), threshold=threshold, pr_auc=quality,
                f1=ratio(2 * tp, 2 * tp + fp + fn), precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), fpr=ratio(fp, tn + fp), tn=tn, fp=fp, fn=fn, tp=tp)


def test_once(frame, baseline, models, private, thresholds, manifest):
    """Cache one evaluation. Reject a mismatched, incomplete or altered cache."""
    if not thresholds.keys() == {'url_cnn', 'url_baseline'}:
        raise ValueError('Freeze both thresholds first')
    if any(not 0 <= x <= 1 for x in thresholds.values()):
        raise ValueError('Invalid threshold')
    ids = frame.row_id.to_numpy(dtype='<i8')
    if hashlib.sha256(ids.tobytes()).hexdigest() != manifest['splits']['test']['row_ids_sha256']:
        raise ValueError('Not the team test partition')
    key = dict(thresholds=thresholds, split=manifest['splits']['test'], csv=manifest['csv_sha256'],
               files={k: digest(models / k) for k in ('url_cnn.pt', 'url_config.json', 'url_baseline.joblib')})
    path, record = private/'url_test_predictions.csv', private/'url_test_run.json'
    if path.exists() or record.exists():
        saved = read_json(record)
        if saved['frozen'] != key or saved['sha256'] != digest(path):
            raise ValueError('Frozen inputs or predictions changed. Recover the original files.')
        mode = 'Restored cached test predictions'
    else:
        # Reserve this evaluation before calling either estimator.
        with record.open('x', encoding='utf-8') as stream:
            json.dump(dict(frozen=key, sha256=None), stream)
        pred = frame[['row_id','y']].copy()
        pos = list(baseline.classes_).index(1)
        pred['url_baseline'] = baseline.predict_proba(frame.URL)[:, pos].astype('float64')
        pred['url_cnn'] = score_urls(frame.URL.tolist(), models)
        pred.to_csv(path, index=False, encoding='utf-8')
        save_json(record, dict(frozen=key, sha256=digest(path)))
        mode = 'Scored both frozen models once'
    pred = pd.read_csv(path, float_precision='round_trip')
    if not pred[['row_id','y']].equals(frame[['row_id','y']].reset_index(drop=True)):
        raise ValueError('Misaligned test predictions')
    return pred, mode


def controls(path):
    data = pd.read_csv(path, keep_default_na=False)
    if list(data) != ['url','intent','technique'] or data.intent.value_counts().to_dict() != {0:5, 1:5}:
        raise ValueError('Expected ten controls with five rows of each intent')
    if data.url.nunique() != 10 or not data.url.str.fullmatch(r'https?://[a-zA-Z0-9-]+\.example/\S*').all():
        raise ValueError('Expected distinct synthetic strings on reserved .example domains')
    if data.technique.nunique() < 3 or data.technique.str.strip().eq('').any():
        raise ValueError('Describe at least three string properties')
    return data


def example_rows(test, pred, threshold, seed=42):
    """Draw reproducible examples. Break clickable links for offline display."""
    df = pred.merge(test[['row_id','URL']], on='row_id', validate='one_to_one')
    df['alert'] = (df.url_cnn >= threshold).astype(int)
    wrong = df[df.y != df.alert]
    rows = []
    for y in (1, 0):
        part = wrong[wrong.y == y]
        rows.append(part.sample(n=min(5, len(part)), random_state=seed))
    result = pd.concat(rows, ignore_index=True)
    result['URL'] = result.URL.str.replace('://', '[:]//', regex=False).str.replace('.', '[.]', regex=False)
    return result[['row_id','y','url_cnn','alert','URL']]
