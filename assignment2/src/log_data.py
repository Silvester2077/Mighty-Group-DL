"""Loghub HDFS_v1, fixed block sample and exact-sequence overlap."""
import base64
import hashlib
import json
from pathlib import Path
import re
import zlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/hdfs'
ART = ROOT/'artifacts'
MODELS = ROOT/'models'
PRIVATE = ROOT/'private'
SEED = 42
FILES = ('Event_traces.csv', 'anomaly_label.csv', 'HDFS.log_templates.csv')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf8')


def parse(text):
    if not re.fullmatch(r"[\s\[\]',\"E0-9]+", text):
        raise ValueError('Unexpected Features format')
    ids = re.findall(r'\d+', text)
    if not ids:
        raise ValueError('Empty sequence')
    return tuple('E'+s for s in ids)


def load_logs():
    events, labels, templates = (pd.read_csv(DATA/f, dtype=str, keep_default_na=False)
                                  for f in FILES)
    frame = events[['BlockId','Features']].merge(labels[['BlockId','Label']],
                on='BlockId', how='outer', validate='one_to_one', indicator=True)
    if not frame._merge.eq('both').all() or frame.BlockId.eq('').any():
        raise ValueError('Unmatched or missing block')
    frame = frame.sort_values('BlockId').reset_index(drop=True)
    frame['y'] = frame.Label.map({'Normal':0, 'Anomaly':1}).astype('int64')
    lookup = templates.set_index('EventId', verify_integrity=True).EventTemplate.to_dict()
    sample, _ = train_test_split(frame.index.to_numpy(), train_size=150000,
                                 stratify=frame.y, random_state=SEED)
    def split(ids, frac):
        return train_test_split(ids, test_size=frac, stratify=frame.y.iloc[ids],
                                random_state=SEED)
    tr, rest = split(sample, .30)
    va, te = split(rest, .50)
    codes = np.zeros(len(frame), dtype=np.uint8)
    parts = {}
    for k, (name, ids) in enumerate(zip(('train','val','test'), (tr,va,te)), 1):
        codes[ids] = k
        part = frame.loc[ids, ['BlockId','Features','y']].reset_index(drop=True)
        part['seq'] = part.pop('Features').map(parse)
        parts[name] = part
    assert np.count_nonzero(codes) == len(sample) == 150000
    full = pd.concat(parts.values(), ignore_index=True)
    assert full.BlockId.is_unique
    distinct = set().union(*full.seq)
    assert distinct <= lookup.keys()
    known = set(parts['train'].seq)
    parts['test']['unseen'] = parts['test'].seq.map(lambda s: s not in known)
    lengths = full.seq.map(len)
    manifest = dict(source='https://zenodo.org/records/8196385/files/HDFS_v1.zip',
        sha256={f:digest(DATA/f) for f in FILES}, seed=SEED, joined=len(frame),
        method='BlockId ascending, stratified train_test_split: train_size=150000, test_size=.30 then .50',
        encoding='base64(zlib(uint8)) in sorted source order: excluded=0 train=1 val=2 test=3',
        codes=base64.b64encode(zlib.compress(codes.tobytes(),9)).decode(),
        sample=dict(n=len(full), positives=int(full.y.sum()), events=len(distinct),
                    median=float(lengths.median()), p95=float(lengths.quantile(.95)),
                    maximum=int(lengths.max())),
        splits={k:dict(n=len(v), positives=int(v.y.sum()),
                       ids_sha256=hashlib.sha256('\n'.join(v.BlockId).encode()).hexdigest())
                for k,v in parts.items()})
    path = ART/'hdfs_split.json'
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError('Source or split differs from the frozen manifest')
    else:
        save_json(path,manifest)
    return parts, lookup, manifest
