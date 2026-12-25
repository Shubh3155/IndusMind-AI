"""Validate NASA FD001 and derive uncapped remaining cycles."""
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["engine", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + [
    f"sensor_{i}" for i in range(1, 22)
]


def load(path: Path, truth: Path | None = None):
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df.columns = COLUMNS
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Non-finite measurement")
    ids = sorted(df.engine.unique())
    if ids != list(range(1, len(ids) + 1)):
        raise ValueError("Expected consecutive engine IDs starting at 1")
    groups = df.groupby("engine")
    if not df.cycle.eq(groups.cumcount() + 1).all():
        raise ValueError("Missing, duplicate or unordered cycle")
    df["rul"] = groups.cycle.transform("max") - df.cycle
    if truth is not None:
        offsets = pd.read_csv(truth, sep=r"\s+", header=None)
        if offsets.shape != (len(ids), 1) or not offsets[0].between(0, np.inf, inclusive="left").all():
            raise ValueError("Expected one nonnegative offset per engine")
        df["rul"] += df.engine.map(dict(zip(ids, offsets[0], strict=True)))
    return df


if __name__ == "__main__":
    raw = Path("data/raw")
    for split in ("train", "test"):
        truth = raw / "RUL_FD001.txt" if split == "test" else None
        frame = load(raw / f"{split}_FD001.txt", truth)
        print(split, len(frame), "rows,", frame.engine.nunique(), "engines")
        print(frame.groupby("engine").tail(1)[["engine", "cycle", "rul"]].head(2))
