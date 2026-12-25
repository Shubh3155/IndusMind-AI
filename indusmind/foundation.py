"""Frozen, univariate forecasts for FD001. Use only train_FD001.txt."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .cmapss import load
from .features import SENSORS, OUT

ROOT = OUT.parent / "foundation"
CONTEXT, HORIZON = 64, 10
MODELS = {
    "chronos": ("amazon/chronos-bolt-tiny", "b2a474ce261ca45f27a2113e01fc731cf34f9095",
                "75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32"),
    "timesfm": ("google/timesfm-2.5-200m-pytorch", "1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
                "2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8"),
}


def checkpoint(name, download=False):
    repo, revision, digest = MODELS[name]
    path = ROOT / name
    if download:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=repo, revision=revision, local_dir=path,
                          allow_patterns=["config.json", "model.safetensors"], token=False)
    with (path / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Invalid {name} checkpoint")
    return path


def examples(d, train_ids, val_ids):
    if set(train_ids) & set(val_ids):
        raise ValueError("Overlapping engine partitions")
    scale = d[d.engine.isin(train_ids)][SENSORS].std(ddof=0)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid sensor scales")
    keys, past, future = [], [], []
    for engine, g in d[d.engine.isin(val_ids)].groupby("engine"):
        values = g[SENSORS].to_numpy(dtype=np.float32)
        for t in range(CONTEXT, len(g)-HORIZON+1, HORIZON):
            keys.extend((engine, t, s) for s in SENSORS)
            past.append(values[t-CONTEXT:t].T)
            future.append(values[t:t+HORIZON].T)
    index = pd.DataFrame(keys, columns=["engine", "origin", "sensor"])
    if set(index.engine) != set(val_ids):
        raise ValueError("Insufficient history for one or more engines")
    index["scale"] = index.sensor.map(scale)
    return index, np.vstack(past), np.vstack(future)


def dataset():
    spec = json.loads((OUT / "ready/preprocessing.json").read_text())
    return examples(load(Path("data/raw/train_FD001.txt")), spec["train_ids"], spec["validation_ids"])


def forecast(name, x, download=False):
    import torch
    torch.set_num_threads(4)
    path = checkpoint(name, download)
    if name == "chronos":
        from chronos import BaseChronosPipeline
        pipe = BaseChronosPipeline.from_pretrained(str(path), device_map="cpu", local_files_only=True)
        def apply(batch):
            q, _ = pipe.predict_quantiles(torch.from_numpy(batch), prediction_length=HORIZON,
                                          quantile_levels=[.1, .5, .9])
            return q.cpu().numpy()
    else:
        import timesfm
        pipe = timesfm.TimesFM_2p5_200M_torch(torch_compile=False)
        pipe.load_checkpoint(str(path))
        pipe.compile(timesfm.ForecastConfig(max_context=CONTEXT, max_horizon=128,
                     normalize_inputs=True, per_core_batch_size=32,
                     use_continuous_quantile_head=True, fix_quantile_crossing=True))
        def apply(batch):
            _, q = pipe.forecast(horizon=HORIZON, inputs=list(batch))
            return q[:, :HORIZON, [1, 5, 9]]
    with torch.inference_mode():
        quantiles = np.concatenate([apply(x[i:i+64]) for i in range(0, len(x), 64)])
    if quantiles.shape != (len(x), HORIZON, 3) or not np.isfinite(quantiles).all():
        raise ValueError("Invalid forecasts")
    return np.sort(quantiles, axis=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    keys, x, y = dataset()
    print(x.shape, y.shape, flush=True)
    start = perf_counter()
    q = forecast(args.name, x, args.download)
    print("Load + prediction seconds", round(perf_counter()-start, 2))
    np.savez_compressed(ROOT / (args.name + ".npz"), q=q, x=x, y=y,
                        engine=keys.engine, origin=keys.origin, sensor=keys.sensor.to_numpy(dtype=str))


if __name__ == "__main__":
    main()
