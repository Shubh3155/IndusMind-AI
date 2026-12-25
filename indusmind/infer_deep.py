"""Predict the last cycle of one engine using a trusted local checkpoint."""
import numpy as np
import torch

from .networks import Regressor


def predict_last(path, history):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    window = bundle["window"]
    if len(history) < window:
        raise ValueError("At least 30 cycles are required")
    tail = history.tail(window)
    if tail.engine.isna().any() or tail.engine.nunique() != 1 or not (np.diff(tail.cycle) == 1).all():
        raise ValueError("Expected consecutive cycles from one engine")
    x = tail[bundle["sensors"]].to_numpy(dtype=float)
    scaled = (x - bundle["mean"]) / bundle["std"]
    if not np.isfinite(scaled).all():
        raise ValueError("Invalid sensor reading")
    net = Regressor(bundle["name"])
    net.load_state_dict(bundle["weights"])
    net.eval()
    with torch.no_grad():
        estimate = net(torch.tensor(scaled[None], dtype=torch.float32)).item()
    return max(0., estimate * bundle["scale"])
