"""Offline self-check for the private URL handoff, independent of UCI data."""
from pathlib import Path
import csv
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
    models, private, art = ROOT/'models', ROOT/'private', ROOT/'artifacts'
    meta = read_json(private/'url_test_run.json')
    for name, expected in meta['frozen']['files'].items():
        assert digest(models/name) == expected, name
    assert digest(private/'url_test_predictions.csv') == meta['sha256']
    thresholds = meta['frozen']['thresholds']
    assert all(read_json(models/'thresholds.json')[k] == t for k, t in thresholds.items())
    assert read_json(art/'thresholds_2.json')['url_cnn'] == thresholds['url_cnn']
    assert read_json(models/'url_baseline_run.json')['threshold'] == thresholds['url_baseline']
    val = pd.read_csv(private/'url_val_predictions.csv', float_precision='round_trip')
    test = pd.read_csv(private/'url_test_predictions.csv', float_precision='round_trip')
    manifest = read_json(art/'url_split.json')
    import hashlib
    for part, frame in [('val', val), ('test', test)]:
        ids = frame.row_id.to_numpy(dtype='<i8').tobytes()
        assert hashlib.sha256(ids).hexdigest() == manifest['splits'][part]['row_ids_sha256']
    for name, t in thresholds.items():
        assert select_threshold(val.y.to_numpy(), val[name].to_numpy())[0] == t
    actual = pd.DataFrame([summarize(k, test.y, test[k], t) for k, t in thresholds.items()])
    expected = pd.read_csv(art/'url_metrics.csv', float_precision='round_trip')
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    print('Verified both validation thresholds and all test metrics from the frozen cache.')
    # Only load the trusted baseline built for this handoff.
    baseline = joblib.load(models/'url_baseline.joblib')
    assert list(baseline.classes_) == [0,1]
    model, cfg = load_model(models)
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
    controls(src)
    reference = rows(private/'url_reference.csv')
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp)/'scores.csv'
        assert predict(src, target, models) == len(reference) == 10
        generated = rows(target)
        assert list(generated[0]) == ['url','intent','technique','score','alert']
        for obs, inp, ref in zip(generated, rows(src), reference, strict=True):
            assert all(obs[k] == v for k,v in inp.items())
            assert ref['url'] == obs['url'] and ref['alert'] == obs['alert']
            assert abs(float(ref['score']) - float(obs['score'])) < 1e-6
    print('All ten CLI rows match the notebook reference. No test inputs were rescored.')


if __name__ == '__main__':
    run()
