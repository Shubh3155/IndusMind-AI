"""Check sensitivity to initialization with the selected schedules held fixed."""
import json
import pandas as pd

from .deep import DEVICE, OUT, ROOT, fit, metrics, predict, prepare, read


def main():
    spec = json.loads((OUT / "ready/preprocessing.json").read_text())
    train, x = read("train", spec)
    val, v = read("validation", spec)
    norm = x.mean(0), x.std(0)
    data = prepare(train, x, train.index, *norm)
    windows, endpoints = prepare(val, v, val.index, *norm)
    original = pd.read_csv(ROOT / "predictions.csv")
    pd.testing.assert_frame_equal(endpoints, original[list(endpoints)], check_dtype=False)
    results = []
    for row in pd.read_csv(ROOT / "training.csv").itertuples():
        for seed in (42, 43, 44):
            if seed == 42:
                pred = original[row.name].values
            else:
                model, _, _ = fit(row.name, data, row.epochs, seed=seed)
                pred = predict(model, windows)
            results.append(dict(model=row.name, seed=seed, device=row.device if seed == 42 else DEVICE,
                                **metrics(endpoints.engine.values, endpoints.y.values, pred)))
    df = pd.DataFrame(results)
    df.to_csv(ROOT / "seeds.csv", index=False)
    print(df.groupby("model").mae.agg(["mean", "min", "max"]))


if __name__ == "__main__":
    main()
