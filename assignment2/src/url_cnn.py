"""Character CNN for offline URL classification. Label 1 denotes phishing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

PAD, UNK = 0, 1


def build_vocab(urls):
    """Use only training strings. Sorted characters give stable indices."""
    chars = {c for s in urls for c in s}
    return {char: i for i, char in enumerate(sorted(chars), start=2)}


def encode(urls, vocab, max_len):
    """Keep the original case and the first L characters. Right-pad with zeros."""
    if max_len < 5:
        raise ValueError('L must be at least five')
    out = np.zeros((len(urls), max_len), dtype=np.int64)
    for i, s in enumerate(urls):
        if not isinstance(s, str):
            raise TypeError('Expected strings')
        ids = [vocab.get(c, UNK) for c in s[:max_len]]
        out[i, :len(ids)] = ids
    return out


class UrlCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, num_filters=128, kernel_size=5, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.conv = nn.Conv1d(embed_dim, num_filters, kernel_size)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters, 1)

    def forward(self, x):
        e = self.embedding(x).transpose(1, 2)       # B x 32 x L
        h = torch.relu(self.conv(e))               # B x 128 x (L - 4)
        # Keep windows with at least one real character, including short inputs.
        starts = torch.arange(h.size(2), device=x.device)
        valid = starts[None, :] < x.ne(PAD).sum(1, keepdim=True)
        pooled = h.masked_fill(~valid[:, None, :], 0.0).max(dim=2).values
        return self.fc(self.dropout(pooled)).squeeze(1)


@torch.inference_mode()
def infer(model, x, batch_size=256):
    """Continuous scores in input order, with dropout disabled."""
    if batch_size < 1:
        raise ValueError('Batch size must be positive')
    model.eval()
    return [p for chunk in x.split(batch_size) if len(chunk)
            for p in model(chunk).sigmoid().tolist()]


def load_model(model_dir: Path):
    folder = Path(model_dir)
    config = json.loads((folder / 'url_config.json').read_text(encoding='utf-8'))
    weights = folder / 'url_cnn.pt'
    if hashlib.sha256(weights.read_bytes()).hexdigest() != config['weights_sha256']:
        raise ValueError('CNN weights and configuration do not match')
    m, vocab = config['model'], config['vocab']
    if (config['pad_index'], config['unk_index']) != (PAD, UNK):
        raise ValueError('Unexpected padding or unknown index')
    if sorted(vocab.values()) != list(range(2, m['vocab_size'])):
        raise ValueError('Vocabulary and embedding size do not match')
    if (config['max_len'] < m['kernel_size'] or config['padding'] != 'right'
            or config['truncation'] != 'right' or config['normalization'] != 'none'):
        raise ValueError('Unsupported preprocessing settings')
    model = UrlCNN(**m)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    return model.eval(), config


def score_urls(values: list[str], model_dir: Path) -> list[float]:
    """Score on CPU without applying a decision threshold or fetching any URL."""
    model, config = load_model(model_dir)
    result = []
    for start in range(0, len(values), 256):
        x = encode(values[start:start + 256], config['vocab'], config['max_len'])
        result.extend(infer(model, torch.from_numpy(x)))
    return result
