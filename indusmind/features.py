"""Causal features for complete FD001 histories or their prefixes."""
from pathlib import Path

import numpy as np
import pandas as pd

from .cmapss import load

UP = (2, 3, 4, 8, 11, 13, 15, 17)
DOWN = (7, 12, 20, 21)
SENSORS = [f"sensor_{i}" for i in UP + DOWN]
OUT = Path("artifacts/fd001")


def slope(x, window):
    """OLS slope over the last available observations, in units per cycle."""
    n = np.minimum(np.arange(1, len(x) + 1), window)
    t = np.arange(len(x))
    sums = x.rolling(window, min_periods=1).sum()
    weighted = x.mul(t, axis=0).rolling(window, min_periods=1).sum()
    centered = weighted - sums.mul(t - (n - 1) / 2, axis=0)
    return centered.div(np.maximum(n * (n**2 - 1) / 12, 1), axis=0)


def features(frame):
    if frame.empty or not frame.index.is_unique or frame.engine.isna().any():
        raise ValueError("Expected indexed engine histories")
    parts = []
    for _, g in frame.groupby("engine", sort=False):
        if not np.array_equal(g.cycle, np.arange(1, len(g) + 1)):
            raise ValueError("Expected consecutive cycles starting at 1")
        x = g[SENSORS].astype(float)
        if not np.isfinite(x.to_numpy()).all() or (x.iloc[0] == 0).any():
            raise ValueError("Expected finite readings and nonzero starting values")
        roll = x.rolling(10, min_periods=1)
        mean = roll.mean()
        signs = [1] * len(UP) + [-1] * len(DOWN)
        drift = ((mean - x.iloc[0]) / x.iloc[0].abs()).mul(signs, axis=1)
        blocks = [g[["cycle"]], x, mean.add_suffix("_mean10"),
                  roll.std(ddof=0).add_suffix("_std10"),
                  x.diff().fillna(0).add_suffix("_delta"),
                  slope(x, 10).add_suffix("_slope10"),
                  x.shift(5).fillna(x.iloc[0]).add_suffix("_lag5"),
                  (100 * drift.mean(axis=1)).rename("drift_pct")]
        parts.append(pd.concat(blocks, axis=1))
    return pd.concat(parts).reindex(frame.index)


def evaluate(x, frame):
    """Exploratory comparison, giving each validation engine equal weight."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    groups = frame.engine
    base = ["cycle", *SENSORS]
    sets = {"age": ["cycle"], "raw": base}
    for suffix in ("mean10", "std10", "delta", "slope10", "lag5", "drift_pct"):
        sets[suffix] = base + [c for c in x if c.endswith("_" + suffix) or c == suffix]
    sets["drift_slope"] = sets["slope10"] + ["drift_pct"]
    sets["all"] = list(x)
    rows = []
    for fold, (train, val) in enumerate(GroupKFold(5).split(x, groups=groups), 1):
        result = pd.DataFrame({"engine": groups.iloc[val], "fold": fold,
                               "rul": frame.rul.iloc[val]})
        for name, cols in sets.items():
            model = make_pipeline(StandardScaler(), Ridge(alpha=10))
            model.fit(x.iloc[train][cols], frame.rul.iloc[train])
            pred = model.predict(x.iloc[val][cols]).clip(min=0)
            result[name] = np.abs(pred - result.rul)
        rows.append(result)
    errors = pd.concat(rows)
    def scores(data):
        return data.groupby("engine")[list(sets)].mean().mean()
    return pd.DataFrame({"mae": scores(errors),
                         "last30": scores(errors[errors.rul < 30])})


if __name__ == "__main__":
    d = load(Path("data/raw/train_FD001.txt"))
    x = features(d)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat([d[["engine"]], x, d[["rul"]]], axis=1).to_csv(
        OUT / "training.csv.gz", index=False, float_format="%.10g")
    results = evaluate(x, d)
    results.to_csv(OUT / "validation.csv", float_format="%.4f")
    print(x.shape, results.round(3), sep="\n")
    print(x.loc[9, [c for c in x if c.startswith("sensor_11") or c == "drift_pct"]])
