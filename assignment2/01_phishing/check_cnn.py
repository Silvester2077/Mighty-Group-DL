"""Offline self-check for the private URL handoff, independent of UCI data."""
from pathlib import Path
import csv
import hashlib
import sys
import tempfile

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from predict import predict
from src.url_cnn import PAD, UNK, encode, infer, load_model, score_urls
from src.url_evaluation import controls, digest, read_json, summarize
from train_baseline import select_threshold


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def run():
    if not __debug__:
        raise RuntimeError('Run without -O so that all verification checks are active.')
    models, private, art = ROOT/'models', ROOT/'private', ROOT/'artifacts'
    meta = read_json(private/'url_test_run.json')
    for name, expected in meta['frozen']['files'].items():
        assert digest(models/name) == expected, name
    assert digest(private/'url_test_predictions.csv') == meta['sha256']
    thresholds = meta['frozen']['thresholds']
    assert set(thresholds) == {'url_baseline', 'url_cnn'}
    runtime = read_json(models/'thresholds.json')
    for name, t in thresholds.items():
        assert runtime[name] == t, f'{name} threshold does not match the frozen test run'
    assert read_json(art/'thresholds_2.json')['url_cnn'] == thresholds['url_cnn']
    record = read_json(models/'url_baseline_run.json')
    assert record['threshold'] == thresholds['url_baseline']
    val = pd.read_csv(private/'url_val_predictions.csv', float_precision='round_trip')
    test = pd.read_csv(private/'url_test_predictions.csv', float_precision='round_trip')
    manifest = read_json(art/'url_split.json')
    assert meta['frozen']['csv'] == manifest['csv_sha256']
    assert meta['frozen']['split'] == manifest['splits']['test']
    for part, frame in [('val', val), ('test', test)]:
        info = manifest['splits'][part]
        assert len(frame) == info['rows'] and frame.row_id.is_unique
        assert frame.y.value_counts().to_dict() == {0: info['legitimate'], 1: info['phishing']}
        assert frame[['url_cnn', 'url_baseline']].apply(lambda s: s.between(0, 1).all()).all()
        ids = frame.row_id.to_numpy(dtype='<i8').tobytes()
        assert hashlib.sha256(ids).hexdigest() == info['row_ids_sha256']
    assert not val.row_id.isin(test.row_id).any()
    for name, t in thresholds.items():
        chosen, f1 = select_threshold(val.y.to_numpy(), val[name].to_numpy())
        assert chosen == t, f'{name} does not use its validation F1 threshold'
        print(f'{name} validation threshold {chosen!r}, F1 {f1:.8f}')
        if name == 'url_baseline':
            assert abs(f1 - record['val_f1']) < 1e-9
    actual = pd.DataFrame([summarize(k, test.y, test[k], thresholds[k])
                           for k in ('url_baseline', 'url_cnn')])
    expected = pd.read_csv(art/'url_metrics.csv', float_precision='round_trip')
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    print(f'All test metrics match the frozen cache ({len(test):,} rows).')
    # Only load the trusted baseline built for this handoff.
    baseline = joblib.load(models/'url_baseline.joblib')
    assert list(baseline.classes_) == [0,1]
    assert baseline.named_steps['lr'].C == record['selected_C']
    assert (models/'url_baseline.joblib').stat().st_size == record['model_bytes']
    model, cfg = load_model(models)
    assert cfg['manifest'] == manifest['splits']
    assert not model.training and next(model.parameters()).device.type == 'cpu'
    L = cfg['max_len']
    probe = ['q','☃','w'*(L+12),'q'] * 70
    x = torch.from_numpy(encode(probe,cfg['vocab'],L))
    assert x[1,0].item() == UNK and x[0,1:].eq(PAD).all() and x[2].ne(PAD).all()
    s = score_urls(probe, models)
    np.testing.assert_allclose(s, infer(model, x, 13), atol=1e-6, rtol=0)
    assert s[0] == s[3] and len(s) == 280 and score_urls([], models) == []
    assert summarize('boundary',[0,1],[0.25,0.5],0.5)['tp'] == 1
    assert select_threshold([1,0,0,1], [0.9,0.8,0.7,0.6])[0] == 0.9
    assert np.isnan(summarize('single',[0,0],[0.,0.],0.5)['recall'])
    print('CPU reload, batch order, unknowns, padding, truncation, threshold ties and boundary passed.')
    src = ROOT/'redteam_urls.csv'
    sample = controls(src)
    reference = rows(private/'url_reference.csv')
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp)/'scores.csv'
        assert predict(src, target, models) == len(reference) == 10
        generated = rows(target)
        assert list(generated[0]) == ['url','intent','technique','score','alert']
        saved = ROOT/'redteam_scored.csv'
        if saved.is_file():
            for old, new in zip(rows(saved), generated, strict=True):
                assert old.keys() == new.keys()
                assert all(old[k] == new[k] for k in new if k != 'score')
                assert abs(float(old['score']) - float(new['score'])) <= 1e-6
                assert old['alert'] == str(int(float(old['score']) >= thresholds['url_cnn']))
        errors = []
        for obs, inp, ref in zip(generated, rows(src), reference, strict=True):
            assert all(obs[k] == v for k,v in inp.items())
            assert ref['url'] == obs['url'] and ref['alert'] == obs['alert']
            for result in (obs, ref):
                score = float(result['score'])
                assert 0 <= score <= 1
                assert result['alert'] == str(int(score >= thresholds['url_cnn']))
            errors.append(abs(float(ref['score']) - float(obs['score'])))
        assert max(errors) <= 1e-6
    print(f'All ten CLI decisions match the notebook. Maximum score difference {max(errors):.9g}.')
    alerts = np.array([int(row['alert']) for row in generated])
    print(f'Alerts {alerts.sum()}/10 across {sample.technique.nunique()} properties. '
          f'Missed positive controls {sum((sample.intent == 1) & (alerts == 0))}/5. '
          f'Flagged negative controls {sum((sample.intent == 0) & (alerts == 1))}/5.')
    print('The controls use assigned labels. No test inputs were rescored.')


if __name__ == '__main__':
    run()
