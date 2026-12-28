"""Validate saved predictions and CPU inference without another test-set pass."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from src.log_data import ART, MODELS, PRIVATE, digest, load_logs
from src.log_evaluation import frozen_test, read, shuffle_events
from src.log_rnn import encode, infer, load_model, score_events
from train_baseline import select_threshold
from train_logs import counts


def check():
    torch.set_num_threads(2)
    parts, templates, manifest = load_logs()
    train, val, test = parts.values()
    assert list(map(len,parts.values())) == [105000,22500,22500]
    assert sum(p.y.sum() for p in parts.values()) == manifest['sample']['positives']
    assert len(set().union(*(set(p.BlockId) for p in parts.values()))) == 150000
    assert (test.unseen == ~test.seq.isin(train.seq)).all()
    assert all(set(s)<=templates.keys() for s in test.seq)
    model,cfg = load_model(MODELS)
    vocab,limit = cfg['vocab'],cfg['max_len']
    assert set(vocab)==set().union(*train.seq)
    assert limit==train.seq.map(len).max()
    assert not model.training and next(model.parameters()).device.type=='cpu'
    assert cfg['parameters']==sum(p.numel() for p in model.parameters())
    assert cfg['best_epoch']==1+np.argmax([r['val_ap'] for r in cfg['history']])
    print('PASS join, split, unseen membership, vocabulary, configuration, checkpoint')
    probe = ['E5 E11','E999','E5 E11',' '.join(['E5']*(limit+1))]
    x,l = encode([s.split() for s in probe],vocab,limit)
    assert l.tolist()==[2,1,2,limit] and x[1,0]==1 and x[1,1:].eq(0).all()
    np.testing.assert_allclose(infer(model,(x,l)),infer(model,(torch.nn.functional.pad(x,(0,4)),l)),atol=1e-6)
    outputs = score_events(probe,MODELS)
    assert outputs[0]==outputs[2] and score_events([],MODELS)==[]
    try:
        score_events([' '],MODELS)
        raise AssertionError('Empty sequence accepted')
    except ValueError:
        pass
    print('PASS padding invariance, UNK, truncation, duplicates, empty input')
    run=read(ART/'log_run.json')
    assert cfg==run['config'] and digest(MODELS/'log_baseline.joblib')==run['baseline_sha256']
    bundle=joblib.load(MODELS/'log_baseline.joblib')
    assert bundle['vocab']==vocab and bundle['model'].class_weight=='balanced'
    saved=pd.read_csv(PRIVATE/'log_val_predictions.csv')
    assert saved[['BlockId','y']].equals(val[['BlockId','y']])
    reference=bundle['model'].predict_proba(counts(val.seq,vocab))[:,1]
    np.testing.assert_allclose(reference,saved.log_baseline,atol=1e-10,rtol=0)
    scores=score_events(val.seq.map(' '.join).tolist(),MODELS)
    np.testing.assert_allclose(scores,saved.log_rnn,atol=1e-6,rtol=0)
    pred,thresholds=frozen_test(test)
    assert np.array_equal(np.array(scores)>=thresholds['log_rnn'],saved.log_rnn>=thresholds['log_rnn'])
    for key,t in thresholds.items():
        cutoff,f=select_threshold(val.y.to_numpy(),saved[key].to_numpy())
        assert cutoff==t and f==run['validation'][key]['f1']
    print('PASS two CPU reloads, validation parity on 22500 blocks, maximum-F1 thresholds')
    table=pd.read_csv(ART/'log_metrics.csv')
    assert set(zip(table.model,table.subset))=={(m,s) for m in thresholds for s in ['all','unseen']}
    for row in table.itertuples():
        part=pred if row.subset=='all' else pred[pred.unseen]
        y=part.y
        s=part[row.model]
        alert=s>=thresholds[row.model]
        assert row.n==len(y) and row.threshold==thresholds[row.model]
        assert (row.tn,row.fp,row.fn,row.tp)==tuple(np.bincount(2*y+alert,minlength=4))
        np.testing.assert_allclose([row.pr_auc,row.f1,row.precision,row.recall,row.fpr],
            [average_precision_score(y,s),f1_score(y,alert),precision_score(y,alert),
             recall_score(y,alert),alert[y==0].mean()],rtol=0,atol=1e-12)
    order=read(ART/'log_order.json')
    assert np.array_equal(counts(test.seq,vocab),counts(shuffle_events(test.seq),vocab))
    assert order['original']==average_precision_score(pred.y,pred.log_rnn)
    assert order['shuffled']==average_precision_score(pred.y,pred.shuffled)
    assert order['delta']==order['shuffled']-order['original']
    print('PASS frozen test digest, four metric rows, order experiment')


if __name__=='__main__':
    check()
