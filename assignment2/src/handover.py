"""Part 3.1. Verify a joint model folder and compare real CLI outputs with frozen scores."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART, MODELS, PRIVATE = (ROOT/p for p in ('artifacts','models','private'))


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_bundle(folder=MODELS):
    run = read(ART/'log_run.json')
    settings = read(folder/'thresholds.json')
    expected = {'url_baseline':read(folder/'url_baseline_run.json')['threshold'],
                'url_cnn':read(ART/'thresholds_2.json')['url_cnn'],
                **{k:v['threshold'] for k,v in run['validation'].items()}}
    require(settings == expected, 'Wrong model thresholds')
    require(read(ART/'thresholds_3.json') == {k:expected[k] for k in run['validation']},
            'Wrong log thresholds')
    require(read(folder/'log_config.json') == run['config'], 'Log configuration changed')
    require(sha(folder/'log_baseline.joblib') == run['baseline_sha256'], 'Wrong count model')
    for name,cfg in [('url_cnn','url_config'),('log_rnn','log_config')]:
        require(sha(folder/(name+'.pt')) == read(folder/(cfg+'.json'))['weights_sha256'],
                name+' weights mismatch')
    for name,h in read(ART/'handover_hashes.json').items():
        require(sha(folder/name)==h, 'Unmatched model file: '+name)
    return settings


def sample_blocks(test,n=20,seed=42):
    """Use the complete ordered test split, never a label-filtered sample."""
    expected = read(ART/'hdfs_split.json')['splits']['test']
    checksum = hashlib.sha256('\n'.join(test.BlockId).encode()).hexdigest()
    require(checksum==expected['ids_sha256'] and test.BlockId.is_unique,'Wrong test split')
    selected = test.sample(n=n,replace=False,random_state=seed)
    return pd.DataFrame({'BlockId':selected.BlockId,'events':selected.seq.map(' '.join)}).reset_index(drop=True)


def prepare():
    """One-time private handoff from the two original experiment packages."""
    from src.log_data import load_logs
    from src.log_evaluation import frozen_test
    from sklearn.metrics import average_precision_score, confusion_matrix
    meta = read(PRIVATE/'url_test_run.json')
    for name,h in meta['frozen']['files'].items():
        require(sha(MODELS/name)==h,'URL file mismatch: '+name)
    require(sha(PRIVATE/'url_test_predictions.csv')==meta['sha256'],'URL cache mismatch')
    thresholds = {**meta['frozen']['thresholds'],**read(ART/'thresholds_3.json')}
    require(read(MODELS/'thresholds.json')==thresholds,'Check the four thresholds before preparing')
    parts,_,_ = load_logs()
    test = parts['test']
    pred,_ = frozen_test(test)
    for prefix,frame in [('url',pd.read_csv(PRIVATE/'url_test_predictions.csv')),
                         ('log',pred)]:
        for row in pd.read_csv(ART/(prefix+'_metrics.csv')).itertuples():
            part = frame if row.subset=='all' else frame[frame.unseen]
            scores = part[row.model]
            require(row.threshold==thresholds[row.model],'Metric threshold mismatch')
            cm = confusion_matrix(part.y,scores>=row.threshold,labels=[0,1]).ravel()
            require(tuple(cm)==(row.tn,row.fp,row.fn,row.tp),'Wrong confusion matrix')
            require(abs(average_precision_score(part.y,scores)-row.pr_auc)<1e-7,'Wrong AP')
    files = [*meta['frozen']['files'],'url_baseline_run.json','log_config.json',
             'log_rnn.pt','log_baseline.joblib']
    (ART/'handover_hashes.json').write_text(json.dumps({f:sha(MODELS/f) for f in files},indent=2)+'\n')
    verify_bundle()
    rows = sample_blocks(test)
    ref = pred.set_index('BlockId').loc[rows.BlockId,['log_rnn']].rename(columns={'log_rnn':'score'})
    ref['alert'] = (ref.score>=thresholds['log_rnn']).astype(int)
    rows.to_csv(ROOT/'hdfs_20.csv', index=False)
    rows[['BlockId']].to_csv(PRIVATE/'hdfs_20_ids.csv',index=False)
    ref.to_csv(PRIVATE/'log_reference.csv')
    selected = ['redteam_urls.csv','hdfs_20.csv','private/url_reference.csv','private/log_reference.csv']
    (PRIVATE/'inputs.json').write_text(json.dumps({k:sha(ROOT/k) for k in selected},indent=2))
    print('Verified both frozen caches and six metric rows. Selected 20 distinct test IDs with seed 42.')


def compare(field):
    source,target,reference,key,name,n = {
        'url':('redteam_urls','redteam_scored','url_reference','url','url_cnn',10),
        'events':('hdfs_20','hdfs_20_scored','log_reference','BlockId','log_rnn',20)
    }[field]
    threshold = verify_bundle()[name]
    for f,h in read(PRIVATE/'inputs.json').items():
        require(sha(ROOT/f)==h,'Demo file changed: '+f)
    def table(path):
        return pd.read_csv(path,dtype=str,keep_default_na=False)
    original = table(ROOT/(source+'.csv'))
    output = table(ROOT/(target+'.csv'))
    ref = table(PRIVATE/(reference+'.csv'))
    require(list(output)==[*original.columns,'score','alert'],'Wrong columns')
    require(len(output)==n and output[original.columns].equals(original),'Changed input rows')
    require(output[key].equals(ref[key]) and ref[key].is_unique,'Reference misaligned')
    score = output.score.astype(float)
    require(score.between(0,1).all() and output.alert.isin(['0','1']).all(),'Invalid output')
    difference = (score-ref.score.astype(float)).abs()
    wrong = (output.alert!=ref.alert)|(output.alert.astype(int)!=(score>=threshold))
    require(difference.le(1e-6).all() and not wrong.any(),'CLI differs from frozen predictions')
    return dict(model=name,rows=n,alerts=int(output.alert.astype(int).sum()),
                max_abs_error=float(difference.max()),decision_errors=int(wrong.sum()))


if __name__=='__main__':
    prepare()
