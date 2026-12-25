"""Frozen FD001 checkpoint evaluation, one endpoint per engine."""
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .cmapss import load
from .features import OUT, features
from .networks import NAMES, Regressor
from .prepare import transform

DEST = OUT / "final"
HASHES = {
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}


def scores(actual, pred):
    err = np.asarray(pred, dtype=float) - np.asarray(actual)
    if not np.isfinite(err).all():
        raise ValueError("Nonfinite error")
    return dict(mae=np.abs(err).mean(), rmse=np.sqrt(np.mean(err**2)),
                nasa=np.expm1(np.where(err > 0, err/10, -err/13)).sum(),
                bias=err.mean(), max_over=err.max(), worst_shortfall=-err.min(),
                within10=int((abs(err) <= 10).sum()), over30=int((err > 30).sum()))


def main():
    torch.set_num_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    raw = Path("data/raw")
    for file, digest in HASHES.items():
        if sha256((raw/file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected archive content for {file}")
    d = load(raw/"test_FD001.txt", raw/"RUL_FD001.txt")
    last = d.groupby("engine").tail(1).sort_values("engine")
    result = last[["engine", "cycle", "rul"]].reset_index(drop=True)
    np.testing.assert_array_equal(result.engine, np.arange(1, 101))
    np.testing.assert_array_equal(result.rul, np.loadtxt(raw/"RUL_FD001.txt"))
    inputs = d.drop(columns="rul")
    x = features(inputs).loc[last.index]
    paths = {}
    for name in ["linear", "ridge", "forest", "xgboost", "tuned", "capped"]:
        folder = "optimization" if name in ("capped", "tuned") else "models"
        path = OUT / folder / f"{name}.joblib"
        saved = joblib.load(path)
        spec = saved["preprocessing"]
        values = x[spec["columns"]].to_numpy()
        if saved.get("input_key") == "standardized":
            values = transform(x, spec)
        result[name] = saved["model"].predict(values).clip(min=0)
        paths[name] = path
    for name in NAMES:
        path = OUT / "deep" / f"{name}.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = Regressor(name)
        model.load_state_dict(saved["weights"])
        model.eval()
        seq = np.stack([g[saved["sensors"]].tail(saved["window"]).to_numpy()
                        for _, g in inputs.groupby("engine", sort=True)])
        z = (seq - saved["mean"]) / saved["std"]
        with torch.no_grad():
            result[name] = model(torch.tensor(z, dtype=torch.float32)).numpy().clip(0)*saved["scale"]
        paths[name] = path
    table = pd.DataFrame({k: scores(result.rul, result[k]) for k in paths}).T.sort_values("mae")
    table.to_csv(DEST/"scores.csv", index_label="model")
    result.to_csv(DEST/"predictions.csv", index=False)
    (DEST/"checkpoints.txt").write_text("".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n"
                                                 for p in paths.values()))
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
