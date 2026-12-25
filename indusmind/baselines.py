"""FD001 regression benchmarks on the fixed development split."""
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge

from .features import OUT


def candidates():
    from xgboost import XGBRegressor

    return {
        "linear": ("standardized", LinearRegression()),
        "ridge": ("standardized", Ridge(alpha=10)),
        "forest": ("raw", RandomForestRegressor(
            n_estimators=120, min_samples_leaf=4, max_features=0.6,
            random_state=42, n_jobs=2)),
        "xgboost": ("raw", XGBRegressor(
            n_estimators=250, learning_rate=.05, max_depth=5, subsample=.85,
            colsample_bytree=.8, tree_method="hist", random_state=42, n_jobs=2)),
    }


def metrics(engine, y, pred):
    error = np.asarray(pred, dtype=float) - y
    if not np.isfinite(error).all():
        raise ValueError("Invalid predictions")
    loss = pd.DataFrame({"engine": engine, "abs": abs(error), "sq": error**2})
    means = loss.groupby("engine").mean()
    late = loss[y < 30].groupby("engine")["abs"].mean()
    return dict(mae=means["abs"].mean(), rmse=np.sqrt(means.sq.mean()),
                final30_mae=late.mean(),
                phm_sum=np.expm1(np.where(error < 0, -error/13, error/10)).sum())


def check_split(train, val, spec):
    if set(train["engine"]) & set(val["engine"]):
        raise ValueError("Shared engines")
    for data, key in ((train, "train_ids"), (val, "validation_ids")):
        if set(data["engine"]) != set(spec[key]):
            raise ValueError("Unexpected engine split")
        if data["raw"].shape != (len(data["y"]), len(spec["columns"])):
            raise ValueError("Unexpected feature shape")
        expected = ((data["raw"] - spec["mean"]) / spec["scale"]).astype(np.float32)
        np.testing.assert_allclose(data["standardized"], expected)


def run():
    ready, out = OUT / "ready", OUT / "models"
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((ready / "preprocessing.json").read_text())
    def read(name):
        with np.load(ready / f"{name}.npz", allow_pickle=False) as f:
            return {k: f[k] for k in ("engine", "cycle", "y", "raw", "standardized", "end")}
    train, val = read("train"), read("validation")
    check_split(train, val, spec)
    results = {}
    predictions = pd.DataFrame({k: val[k] for k in ("engine", "cycle", "y")})
    for name, (key, model) in candidates().items():
        x = val[key]
        model.fit(train[key], train["y"])
        pred = model.predict(x).clip(min=0)
        predictions[name] = pred
        row = metrics(val["engine"], val["y"], pred)
        idx = val["end"]
        row["sequence_endpoint_mae"] = metrics(
            val["engine"][idx], val["y"][idx], pred[idx])["mae"]
        path = out / (name + ".joblib")
        joblib.dump(dict(model=model, input_key=key, preprocessing=spec), path, compress=3)
        restored = joblib.load(path)["model"]
        np.testing.assert_allclose(restored.predict(x).clip(min=0), pred)
        timings = []
        for _ in range(11):
            start = perf_counter()
            model.predict(x[:1])
            timings.append((perf_counter() - start) * 1000)
        row.update(single_ms=np.median(timings), compressed_bytes=path.stat().st_size)
        results[name] = row
        print(name, row["mae"], flush=True)
    table = pd.DataFrame.from_dict(results, orient="index").rename_axis("model")
    table.to_csv(out / "scores.csv", float_format="%.6g")
    predictions.to_csv(out / "validation_predictions.csv", index=False)


if __name__ == "__main__":
    run()
