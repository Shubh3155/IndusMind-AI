"""FD001 development study. Select on training engines only."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .baselines import candidates, check_split, metrics
from .features import OUT

DEST = OUT / "optimization"


def read(split):
    with np.load(OUT / "ready" / f"{split}.npz", allow_pickle=False) as f:
        return {k: f[k] for k in ("engine", "cycle", "y", "raw", "standardized")}


def folds(d):
    return list(GroupKFold(5).split(d["raw"], groups=d["engine"]))


def fit_predict(model, x, y, test, cap=None):
    model.fit(x, y if cap is None else np.minimum(y, cap))
    return model.predict(test).clip(min=0)


def regression(name, params):
    key, model = candidates()[name]
    model.set_params(**params)
    return make_pipeline(StandardScaler(), model) if key == "standardized" else model


def cv(d, name, params, cap=None):
    rows = []
    for fold, (a, b) in enumerate(folds(d), 1):
        pred = fit_predict(regression(name, params), d["raw"][a], d["y"][a],
                           d["raw"][b], cap)
        rows.append(dict(fold=fold, **metrics(d["engine"][b], d["y"][b], pred)))
    return pd.DataFrame(rows)


def tune(d):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=6))
    def objective(t):
        params = dict(n_estimators=t.suggest_int("n_estimators", 80, 320, step=40),
                      max_depth=t.suggest_int("max_depth", 2, 6),
                      learning_rate=t.suggest_float("learning_rate", .02, .15, log=True),
                      min_child_weight=t.suggest_int("min_child_weight", 2, 60),
                      subsample=t.suggest_float("subsample", .6, 1),
                      colsample_bytree=t.suggest_float("colsample_bytree", .45, 1),
                      reg_lambda=t.suggest_float("reg_lambda", 1, 50, log=True))
        scores = cv(d, "xgboost", params)
        scores.to_csv(DEST / f"trial_{t.number}.csv", index=False)
        print(t.number, round(scores.mae.mean(), 3), flush=True)
        return scores.mae.mean()
    study.optimize(objective, n_trials=20)
    study.trials_dataframe().to_csv(DEST / "search.csv", index=False)
    return study.best_params


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    train = read("train")
    best = tune(train)
    (DEST / "best.json").write_text(json.dumps(best, indent=2))
    experiments = {name: (name, {}, None) for name in candidates()}
    experiments.update(tuned=("xgboost", best, None), capped=("xgboost", best, 125))
    rows = []
    for label, args in experiments.items():
        scores = cv(train, *args)
        print(label, scores.mae.mean(), flush=True)
        rows.append(scores.assign(model=label))
        pd.concat(rows).to_csv(DEST / "folds.csv", index=False)

    spec = json.loads((OUT / "ready/preprocessing.json").read_text())
    val = read("validation")
    check_split(train, val, spec)
    preds = pd.DataFrame({k: val[k] for k in ("engine", "cycle", "y")})
    results = {}
    for label, (name, params, cap) in experiments.items():
        model = regression(name, params)
        pred = fit_predict(model, train["raw"], train["y"], val["raw"], cap)
        preds[label] = pred
        err = pred - val["y"]
        results[label] = dict(**metrics(val["engine"], val["y"], pred),
                              over30=int((err > 30).sum()), max_over=err.max())
        if label in ("tuned", "capped"):
            path = DEST / f"{label}.joblib"
            joblib.dump(dict(model=model, preprocessing=spec, cap=cap), path, compress=3)
            np.testing.assert_allclose(joblib.load(path)["model"].predict(val["raw"]).clip(min=0), pred)
    preds.to_csv(DEST / "predictions.csv", index=False)
    pd.DataFrame(results).T.to_csv(DEST / "scores.csv", float_format="%.7g")


if __name__ == "__main__":
    main()
