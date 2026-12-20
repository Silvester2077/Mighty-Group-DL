"""CPU inference for notebook 05. Run notebook 04 to build the local model cache."""

import json

import numpy as np
import torch

from .dlc_data import ARTIFACTS, CACHE


def load_mlp(seed=None):
    """Restore the validation winner by default, or a specific trained seed."""
    from artifacts.cache.models.mlp_arch import MLP

    summary = json.loads((ARTIFACTS / "mlp_summary.json").read_text(encoding="utf-8"))
    if seed is None:
        seed = summary["final_seed"]
    if seed not in [run["seed"] for run in summary["runs"]]:
        raise ValueError(f"No training run for seed {seed}")
    path = CACHE / "models" / f"mlp_seed{seed}.pt"
    model = MLP(**summary["architecture"])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def predict_scores(model, X):
    """Return one sigmoid attack score per preprocessed row, preserving order."""
    model.eval()
    rows = torch.as_tensor(X, dtype=torch.float32)
    if rows.ndim != 2:
        raise ValueError("Expected a matrix of shape (flows, features)")
    scores = [model(batch).sigmoid() for batch in rows.split(16_384)]
    return torch.cat(scores).numpy()
