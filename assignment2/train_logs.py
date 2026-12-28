"""Part 2.2-2.3. Fit on train, select checkpoints and F1 thresholds on validation."""
import json
import random
import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from threadpoolctl import threadpool_limits
from src.log_data import ART, MODELS, PRIVATE, SEED, digest, load_logs, save_json
from src.log_rnn import LogGRU, encode, infer, load_model
from train_baseline import select_threshold


def counts(sequences, vocab):
    result = np.zeros((len(sequences), len(vocab)), dtype=np.float64)
    for i, row in enumerate(sequences):
        for token in row:
            if token in vocab:
                result[i, vocab[token]-2] += 1
    return result


def train_gru(model, train, labels, validation, truth):
    y = torch.tensor(labels, dtype=torch.float32)
    weight = (len(y)-y.sum())/y.sum()
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = torch.Generator().manual_seed(SEED)
    best, stale, history = -1., 0, []
    for epoch in range(1, 11):
        model.train()
        total = 0.
        for ix in torch.randperm(len(y), generator=rng).split(256):
            optimizer.zero_grad()
            logits = model(train[0][ix], train[1][ix])
            loss = criterion(logits, y[ix])
            loss.backward()
            optimizer.step()
            total += loss.item()*len(ix)
        score = float(ap(truth, infer(model, validation)))
        history.append(dict(epoch=epoch, loss=total/len(y), val_ap=score))
        print(history[-1], flush=True)
        if score > best:
            best, best_epoch, stale = score, epoch, 0
            torch.save(model.state_dict(), MODELS/'log_rnn.pt')
        else:
            stale += 1
            if stale == 2:
                break
    return history, best_epoch


def fit(parts):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    MODELS.mkdir(exist_ok=True)
    PRIVATE.mkdir(exist_ok=True)
    if (PRIVATE/'log_test_run.json').exists() or (ART/'log_run.json').exists():
        raise RuntimeError('Frozen run exists. Restore its files or reproduce in a fresh folder.')
    tr, va = parts['train'], parts['val']
    tokens = sorted(set().union(*tr.seq), key=lambda e:int(e[1:]))
    vocab = {t:i for i,t in enumerate(tokens,2)}
    # Retain the complete training range. Only longer future sequences lose a suffix.
    limit = int(tr.seq.map(len).max())
    print('Training max length',limit,'vocab',len(tokens),flush=True)
    with threadpool_limits(limits=2):
        baseline = LogisticRegression(class_weight='balanced', max_iter=2000, random_state=SEED)
        baseline.fit(counts(tr.seq,vocab),tr.y)
        assert baseline.n_iter_.max() < baseline.max_iter
        joblib.dump(dict(model=baseline,vocab=vocab), MODELS/'log_baseline.joblib', compress=3)
        b = baseline.predict_proba(counts(va.seq,vocab))[:,1]
    model = LogGRU(len(vocab)+2)
    history, epoch = train_gru(model,encode(tr.seq,vocab,limit),tr.y.to_numpy(),
                               encode(va.seq,vocab,limit),va.y)
    cfg = dict(architecture='GRU-16-64',vocab=vocab,max_len=limit,pad=0,unk=1,
               truncation='first',weights_sha256=digest(MODELS/'log_rnn.pt'),
               parameters=sum(p.numel() for p in model.parameters()),best_epoch=epoch,
               seed=SEED,history=history,split_sha256=digest(ART/'hdfs_split.json'))
    save_json(MODELS/'log_config.json',cfg)
    finish_validation(va, cfg, b)


def finish_validation(va, cfg, b):
    """Validate the restored checkpoint in its native score precision before CSV export."""
    if (ART/'log_run.json').exists() or (PRIVATE/'log_test_run.json').exists():
        raise RuntimeError('Validation is already frozen')
    restored,_ = load_model(MODELS)
    r = infer(restored, encode(va.seq,cfg['vocab'],cfg['max_len']))
    assert abs(ap(va.y,r)-cfg['history'][cfg['best_epoch']-1]['val_ap']) < 1e-10
    scores = dict(log_baseline=b,log_rnn=r.astype(float))
    validation, thresholds = {}, {}
    for name, values in scores.items():
        t, f = select_threshold(va.y.to_numpy(), values)
        thresholds[name] = t
        validation[name] = dict(ap=float(ap(va.y,values)),f1=f,threshold=t)
    va[['BlockId','y']].assign(**scores).to_csv(PRIVATE/'log_val_predictions.csv',index=False)
    save_json(ART/'thresholds_3.json',thresholds)
    save_json(ART/'log_run.json',dict(config=cfg,validation=validation,
             baseline_sha256=digest(MODELS/'log_baseline.joblib')))
    print(validation)


if __name__ == '__main__':
    fit(load_logs()[0])
