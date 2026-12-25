"""Build FD001 development datasets without reading official test files."""
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from .cmapss import load
from .features import OUT, SENSORS, features

WINDOW = 30
SEED = 42


def fit_spec(x):
    scaler = StandardScaler().fit(x)
    return dict(version="fd001-v1", columns=list(x), mean=scaler.mean_.tolist(),
                scale=scaler.scale_.tolist(), sequence_columns=SENSORS, window=WINDOW)


def transform(x, spec):
    """Use the frozen training statistics in canonical column order."""
    if not x.columns.is_unique or set(x.columns) != set(spec["columns"]):
        raise ValueError("Feature schema mismatch")
    values = x[spec["columns"]].to_numpy(dtype=float)
    z = ((values - spec["mean"]) / spec["scale"]).astype(np.float32)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite normalized features")
    return z


def windows(values, engine, cycle, width):
    """Return complete histories and zero-based positions of their targets."""
    if width < 1 or len(values) < width:
        raise ValueError("Insufficient history")
    starts = np.r_[True, (engine[1:] != engine[:-1]) | (np.diff(cycle) != 1)]
    runs = starts.cumsum()
    ends = np.flatnonzero(runs[width-1:] == runs[:len(runs)-width+1]) + width - 1
    if not len(ends):
        raise ValueError("No complete sequences")
    return values[ends[:, None] + np.arange(1-width, 1)], ends


def prepare(d, out):
    out.mkdir(parents=True, exist_ok=True)
    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    train, val = next(splitter.split(d, groups=d.engine))
    x = features(d)
    spec = fit_spec(x.iloc[train])
    spec.update(seed=SEED, train_ids=sorted(d.engine.iloc[train].unique().tolist()),
                validation_ids=sorted(d.engine.iloc[val].unique().tolist()))
    path = out / "preprocessing.json"
    path.write_text(json.dumps(spec, indent=2))
    spec = json.loads(path.read_text())
    indices = [spec["columns"].index(c) for c in spec["sequence_columns"]]
    for name, idx in [("train", train), ("validation", val)]:
        frame = d.iloc[idx]
        engine = frame.engine.to_numpy(dtype=np.int32)
        cycle = frame.cycle.to_numpy(dtype=np.int32)
        y = frame.rul.to_numpy(dtype=np.int32)
        raw = x.iloc[idx].to_numpy(dtype=float)
        z = transform(x.iloc[idx], spec)
        seq, end = windows(z[:, indices], engine, cycle, spec["window"])
        np.savez_compressed(out / f"{name}.npz", raw=raw, standardized=z, y=y,
                            engine=engine, cycle=cycle, sequences=seq, end=end,
                            sequence_y=y[end])
        print(name, len(set(engine)), raw.shape, seq.shape)
        j = spec["columns"].index("sensor_11")
        print("S11 mean, std before and after", raw[:, j].mean(), raw[:, j].std(),
              z[:, j].mean(), z[:, j].std())


if __name__ == "__main__":
    prepare(load(Path("data/raw/train_FD001.txt")), OUT / "ready")
