"""Warm training-step timings on a single resident FD001 batch."""
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from .deep import OUT, ROOT
from .networks import NAMES, Regressor


def measure(name, device, x, y):
    torch.manual_seed(42)
    model = Regressor(name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, foreach=False)
    x, y = x.to(device), y.to(device)
    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.smooth_l1_loss(model(x), y, beta=.2)
        loss.backward()
        optimizer.step()
    def sync():
        if device == "mps":
            torch.mps.synchronize()
    for _ in range(5):
        step()
    sync()
    times = []
    for _ in range(5):
        start = perf_counter()
        for _ in range(10):
            step()
        sync()
        times.append((perf_counter()-start)*100)
    return np.median(times)


if __name__ == "__main__":
    torch.set_num_threads(4)
    with np.load(OUT / "ready/train.npz") as f:
        x = torch.tensor(f["sequences"][:512])
        y = torch.tensor(f["sequence_y"][:512]/100, dtype=torch.float32)
    table = pd.DataFrame({d: [measure(n, d, x, y) for n in NAMES]
                          for d in ("cpu", "mps")}, index=NAMES)
    table["speedup"] = table.cpu / table.mps
    print(table)
    table.to_csv(ROOT / "device_ms.csv", index_label="model")
