"""One-at-a-time changes from the original XGBoost on the same training folds."""
import json

import pandas as pd

from .optimize import DEST, cv, read, regression


def main():
    train = read("train")
    best = json.loads((DEST / "best.json").read_text())
    # Explicit recorded defaults for the pinned XGBoost release.
    original = regression("xgboost", {"min_child_weight": 1, "reg_lambda": 1}).get_params()
    rows = []
    for key, value in best.items():
        scores = cv(train, "xgboost", {key: value})
        rows.append(dict(parameter=key, original=original[key], tuned=value,
                         mae=scores.mae.mean(), final30_mae=scores.final30_mae.mean()))
    result = pd.DataFrame(rows)
    result.to_csv(DEST / "ablation.csv", index=False)
    print(result)


if __name__ == "__main__":
    main()
