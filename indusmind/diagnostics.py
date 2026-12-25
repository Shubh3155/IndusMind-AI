"""Plot development results after running indusmind.optimize locally."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import OUT, SENSORS
from .optimize import DEST, read

INK, TEAL, RED, GREY = "#172F49", "#007F74", "#BF4A24", "#627889"
MODELS = ["xgboost", "tuned", "capped"]
LABELS = ["Original XGBoost", "Tuned XGBoost", "Tuned + 125 cap"]
COLORS = [GREY, TEAL, RED]


def groups(columns):
    result = {}
    for sensor in SENSORS:
        result[sensor.replace("sensor_", "S")] = [
            i for i, col in enumerate(columns) if col == sensor or col.startswith(sensor + "_")]
    result["Cycle"] = [columns.index("cycle")]
    result["Drift"] = [columns.index("drift_pct")]
    return result


def importance(model, val, columns):
    x = val["raw"].copy()
    rng = np.random.default_rng(42)
    perms = [rng.permutation(len(x)) for _ in range(10)]
    def loss():
        error = np.abs(model.predict(x).clip(min=0) - val["y"])
        return pd.Series(error).groupby(val["engine"]).mean().mean()
    base = loss()
    rows = []
    for name, idx in groups(columns).items():
        original = x[:, idx].copy()
        delta = []
        for perm in perms:
            x[:, idx] = original[perm]
            delta.append(loss() - base)
        x[:, idx] = original
        rows.append(dict(group=name, increase=np.mean(delta), sd=np.std(delta)))
    return pd.DataFrame(rows).sort_values("increase", ascending=False)


def save(fig, name):
    fig.savefig(DEST / f"{name}.png", bbox_inches="tight", dpi=155, pad_inches=.25)
    plt.close(fig)


def main():
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#B9CAD3", "ytick.color": INK, "xtick.color": INK,
                         "axes.titleweight": "bold", "axes.titlelocation": "left"})
    d = pd.read_csv(DEST / "predictions.csv")
    scores = pd.read_csv(DEST / "scores.csv", index_col=0)
    folds = pd.read_csv(DEST / "folds.csv")
    summary = folds.groupby("model").mae.agg(["mean", "std"])
    scores.join(summary).to_csv(DEST / "comparison.csv", float_format="%.6g", index_label="model")
    ranges = pd.cut(d.y, [-1, 29, 59, 124, np.inf], labels=["0–29", "30–59", "60–124", "125+"])
    residuals = d[scores.index].sub(d.y, axis=0)
    bias = residuals.groupby(ranges, observed=True).mean()
    bias.to_csv(DEST / "bias.csv", float_format="%.4f")
    by_engine = residuals.abs().groupby(d.engine).mean()
    by_engine.to_csv(DEST / "engine_mae.csv")
    # Resample whole engines, preserving model pairing and within-engine dependence.
    rng = np.random.default_rng(42)
    changes = []
    for other in ("xgboost", "forest"):
        diff = (by_engine.tuned - by_engine[other]).to_numpy()
        means = rng.choice(diff, size=(10000, len(diff))).mean(axis=1)
        lo, hi = np.quantile(means, [.025, .975])
        changes.append(dict(reference=other, delta=diff.mean(), wins=int((diff < 0).sum()),
                            lower=lo, upper=hi))
    pd.DataFrame(changes).to_csv(DEST / "paired.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, m, title, color in zip(axes, MODELS, LABELS, COLORS):
        ax.scatter(d.y, d[m], color=color, s=4, alpha=.34, linewidths=0)
        ax.plot([0, 275], [0, 275], "--", color=INK, lw=1)
        ax.set(xlim=(0, 275), ylim=(0, 275), xlabel="Actual remaining cycles", aspect="equal")
        ax.set_title(f"{title}   /   {scores.loc[m, 'mae']:.2f} MAE", fontsize=11)
    axes[0].set_ylabel("Predicted remaining cycles")
    save(fig, "predictions")

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for j, (m, title, color) in enumerate(zip(MODELS, LABELS, COLORS)):
        a.hist(residuals[m], bins=np.arange(-170, 151, 5), histtype="step", lw=1.8,
               color=color, label=title)
        b.bar(np.arange(4) + (j-1)*.24, bias[m], .23, color=color)
    a.axvline(0, color=INK, lw=1, ls="--")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    a.set(xlabel="Predicted minus actual (cycles)", ylabel="Readings")
    a.set_title("Error distribution")
    b.axhline(0, color=INK, lw=1)
    b.set_xticks(range(4), bias.index)
    b.set(xlabel="Actual remaining cycles", ylabel="Mean signed error (cycles)")
    b.set_title("Where predictions run high or low")
    save(fig, "errors")

    spec = json.loads((OUT / "ready/preprocessing.json").read_text())
    model = joblib.load(DEST / "tuned.joblib")["model"]
    imp = importance(model, read("validation"), spec["columns"])
    imp.to_csv(DEST / "importance.csv", index=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    a.barh(imp.group, imp.increase, xerr=imp.sd, color=TEAL, ecolor=INK, capsize=2)
    a.invert_yaxis()
    a.set_xlabel("Increase in MAE after shuffling (cycles)")
    a.set_title("Tuned model reliance")
    for m, title, color in zip(MODELS, LABELS, COLORS):
        f = folds[folds.model == m]
        b.plot(f.fold, f.mae, "o-", color=color, label=title)
    forest = folds[folds.model == "forest"]
    b.plot(forest.fold, forest.mae, "s--", color=INK, label="Random Forest")
    b.set(xticks=range(1, 6), xlabel="Held-out engine fold", ylabel="MAE (cycles)")
    b.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    b.set_ylim(bottom=18)
    b.set_title("Five training folds")
    save(fig, "importance")


if __name__ == "__main__":
    main()
