"""CPU GRU and shared offline inference. Inputs are space-separated event IDs."""
from pathlib import Path
import hashlib
import json
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

PAD, UNK = 0, 1


def encode(sequences, vocab, limit):
    if limit < 1 or any(not row for row in sequences):
        raise ValueError("Expected nonempty event sequences and a positive limit")
    lengths = torch.tensor([min(len(s), limit) for s in sequences], dtype=torch.long)
    x = torch.zeros(len(sequences), limit, dtype=torch.long)
    for i, row in enumerate(sequences):
        x[i, :lengths[i]] = torch.tensor([vocab.get(e, UNK) for e in row[:limit]])
    return x, lengths


class LogGRU(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 16, padding_idx=PAD)
        self.gru = nn.GRU(16, 64, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.embedding(x), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.fc(hidden[-1]).squeeze(-1)


@torch.inference_mode()
def infer(model, inputs):
    model.eval()
    x, lengths = inputs
    return torch.cat([model(a, b).sigmoid() for a, b in
                      zip(x.split(256), lengths.split(256), strict=True)]).numpy()


def load_model(model_dir):
    folder = Path(model_dir)
    cfg = json.loads((folder/'log_config.json').read_text(encoding='utf8'))
    weights = folder/'log_rnn.pt'
    if hashlib.sha256(weights.read_bytes()).hexdigest() != cfg['weights_sha256']:
        raise ValueError('GRU checkpoint mismatch')
    vocab = cfg['vocab']
    if (sorted(vocab.values()) != list(range(2, len(vocab)+2)) or
            cfg['architecture'] != 'GRU-16-64' or cfg['truncation'] != 'first' or
            (cfg['pad'], cfg['unk']) != (PAD, UNK)):
        raise ValueError('Unsupported log configuration')
    model = LogGRU(len(vocab)+2)
    model.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu'))
    return model.eval(), cfg


def score_events(values, model_dir):
    """Return sigmoid scores in input order. The caller applies the threshold."""
    if not values:
        return []
    model, cfg = load_model(model_dir)
    result = []
    for i in range(0, len(values), 256):
        batch = [s.split() for s in values[i:i+256]]
        result.extend(infer(model, encode(batch, cfg['vocab'], cfg['max_len'])).tolist())
    return result
