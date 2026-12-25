"""Select epochs on internal engines then refit on the entire training pool."""
import json
import os
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from .baselines import metrics
from .features import OUT
from .networks import NAMES, Regressor
from .prepare import windows

ROOT = OUT / "deep"
DEVICE = os.getenv("FD_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
SCALE = 100.


def read(split, spec):
    with np.load(OUT / "ready" / f"{split}.npz") as f:
        df = pd.DataFrame({k: f[k] for k in ("engine", "cycle", "y")})
        return df, f["raw"][:, [spec["columns"].index(c) for c in spec["sequence_columns"]]]


def prepare(df, x, mask, mean, std):
    d = df.loc[mask].reset_index(drop=True)
    z = ((x[mask] - mean) / std).astype("float32")
    seq, ends = windows(z, d.engine.to_numpy(), d.cycle.to_numpy(), 30)
    return torch.from_numpy(seq), d.iloc[ends].reset_index(drop=True)


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(b.to(DEVICE)) for b in x.split(512)]).cpu().numpy().clip(0)*SCALE


def fit(name, train, epochs, stop=None, seed=42):
    torch.manual_seed(seed)
    net = Regressor(name).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, foreach=False)
    x, d = train
    data = TensorDataset(x, torch.tensor(d.y.values / SCALE, dtype=torch.float32))
    loader = DataLoader(data, batch_size=512, shuffle=True)
    best, chosen, rows = float("inf"), 0, []
    for epoch in range(1, epochs + 1):
        net.train()
        total = torch.zeros((), device=DEVICE)
        for bx, by in loader:
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.smooth_l1_loss(net(bx.to(DEVICE)), by.to(DEVICE), beta=.2)
            loss.backward()
            opt.step()
            total += loss.detach() * len(by)
        if stop is not None:
            sx, sd = stop
            score = metrics(sd.engine.values, sd.y.values, predict(net, sx))["mae"]
            rows.append(dict(model=name, epoch=epoch, train_loss=total.item()/len(d), stop_mae=score))
            if score < best:
                best, chosen = score, epoch
            if epoch - chosen >= 5:
                break
    return net, chosen, rows


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    spec = json.loads((OUT / "ready/preprocessing.json").read_text())
    df, raw = read("train", spec)
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=73)
                .split(raw, groups=df.engine))
    norm = raw[a].mean(0), raw[a].std(0)
    inner, stop = [prepare(df, raw, idx, *norm) for idx in (a, b)]
    mean, std = raw.mean(0), raw.std(0)
    full = prepare(df, raw, df.index, mean, std)
    vd, vx = read("validation", spec)
    assert set(df.engine).isdisjoint(vd.engine)
    valid, result = prepare(vd, vx, vd.index, mean, std)
    prev = pd.read_csv(OUT / "optimization/predictions.csv")
    keys = ["engine", "cycle", "y"]
    result = result.merge(prev, how="left", on=keys, validate="one_to_one")
    assert not result.isna().any().any()
    print(DEVICE, len(inner[0]), len(stop[0]), len(full[0]), len(valid), flush=True)
    summary = []
    for name in NAMES:
        start = perf_counter()
        _, chosen, history = fit(name, inner, 30, stop)
        pd.DataFrame(history).to_csv(ROOT / f"{name}.csv", index=False)
        print(name, "epoch", chosen, "selection seconds", round(perf_counter()-start, 1), flush=True)
        model, _, _ = fit(name, full, chosen)
        path = ROOT / f"{name}.pt"
        torch.save(dict(weights=model.cpu().state_dict(), name=name, epoch=chosen,
                        sensors=spec["sequence_columns"], mean=mean.tolist(), std=std.tolist(),
                        window=30, scale=SCALE), path)
        loaded = Regressor(name)
        loaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["weights"])
        result[name] = predict(loaded.to(DEVICE), valid)
        summary.append(dict(name=name, epochs=chosen, parameters=sum(p.numel() for p in model.parameters()),
                            seconds=perf_counter()-start, device=DEVICE))
        print(name, summary[-1], flush=True)
    result.to_csv(ROOT / "predictions.csv", index=False)
    pd.DataFrame(summary).to_csv(ROOT / "training.csv", index=False)
    scores = {m: metrics(result.engine.values, result.y.values, result[m].values)
              for m in result.columns if m not in keys}
    table = pd.DataFrame(scores).T.sort_values("mae")
    table.to_csv(ROOT / "scores.csv", index_label="model")
    print(table)


if __name__ == "__main__":
    main()
