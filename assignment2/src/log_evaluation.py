"""One frozen evaluation and its paired within-block permutation test."""
import json
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score as ap, confusion_matrix
from src.log_data import ART, MODELS, PRIVATE, SEED, digest, save_json
from src.log_rnn import encode, infer, load_model
from train_logs import counts


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def shuffle_events(seqs):
    rng = np.random.default_rng(SEED)
    result = []
    for seq in seqs:
        row = list(seq)
        rng.shuffle(row)
        assert sorted(row) == sorted(seq)
        result.append(tuple(row))
    return result


def frozen_test(test, allow_first=False):
    torch.set_num_threads(2)
    run = read(ART/'log_run.json')
    config = run['config']
    thresholds = read(ART/'thresholds_3.json')
    assert thresholds == {k:v['threshold'] for k,v in run['validation'].items()}
    assert config['split_sha256'] == digest(ART/'hdfs_split.json')
    expected = read(ART/'hdfs_split.json')['splits']['test']
    import hashlib
    assert hashlib.sha256('\n'.join(test.BlockId).encode()).hexdigest() == expected['ids_sha256']
    record = PRIVATE/'log_test_run.json'
    path = PRIVATE/'log_test_predictions.csv'
    key = digest(ART/'log_run.json')
    if not record.exists():
        if not allow_first or path.exists() or (ART/'log_metrics.csv').exists():
            raise RuntimeError('Restore the private test cache. Do not rerun the held-out comparison.')
        model, cfg = load_model(MODELS)
        assert cfg == config
        assert digest(MODELS/'log_baseline.joblib') == run['baseline_sha256']
        bundle = joblib.load(MODELS/'log_baseline.joblib')
        vocab, limit = cfg['vocab'], cfg['max_len']
        assert bundle['vocab'] == vocab
        assert test.seq.map(len).max() <= limit
        with record.open('x') as f:
            json.dump({'key':key,'sha256':None},f)
        pred = test[['BlockId','y','unseen']].copy()
        pred['log_baseline'] = bundle['model'].predict_proba(counts(test.seq,vocab))[:,1]
        pred['log_rnn'] = infer(model,encode(test.seq,vocab,limit)).astype(float)
        shuffled = shuffle_events(test.seq)
        assert np.array_equal(counts(test.seq,vocab),counts(shuffled,vocab))
        pred['shuffled'] = infer(model,encode(shuffled,vocab,limit)).astype(float)
        pred.to_csv(path,index=False)
        save_json(record,dict(key=key,sha256=digest(path)))
    if read(record) != dict(key=key,sha256=digest(path)):
        raise ValueError('Frozen test data or model record changed')
    pred = pd.read_csv(path)
    assert pred[['BlockId','y','unseen']].equals(test[['BlockId','y','unseen']])
    return pred, thresholds


def summarize(pred, thresholds):
    rows = []
    for name,t in thresholds.items():
        for group,frame in [('all',pred),('unseen',pred[pred.unseen])]:
            y, scores = frame.y, frame[name]
            assert scores.between(0,1).all() and y.nunique()==2
            tn,fp,fn,tp = confusion_matrix(y, scores>=t,labels=[0,1]).ravel()
            rows.append(dict(model=name,subset=group,n=len(y),threshold=t,
                pr_auc=ap(y,scores),f1=2*tp/(2*tp+fp+fn),precision=tp/(tp+fp),
                recall=tp/(tp+fn),fpr=fp/(tn+fp),tn=tn,fp=fp,fn=fn,tp=tp))
    table = pd.DataFrame(rows)
    original, shuffled = float(ap(pred.y,pred.log_rnn)),float(ap(pred.y,pred.shuffled))
    order = dict(original=original,shuffled=shuffled,delta=shuffled-original,seed=SEED)
    table.to_csv(ART/'log_metrics.csv', index=False)
    save_json(ART/'log_order.json',order)
    return table,order
