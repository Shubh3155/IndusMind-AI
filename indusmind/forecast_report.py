"""Compare forecast medians and empirical interval coverage on matched histories."""
import argparse

import numpy as np
import pandas as pd

from .foundation import CONTEXT, HORIZON, MODELS, ROOT, dataset

COLORS = {"Last value": "#8092a2", "Mean 10": "#193550",
          "Chronos": "#007e71", "TimesFM": "#c24722"}
LABELS = {"chronos": "Chronos", "timesfm": "TimesFM"}


def predictions(keys, x, y, models):
    output = {}
    for name in models:
        with np.load(ROOT / f"{name}.npz", allow_pickle=False) as f:
            for col in ("engine", "origin", "sensor"):
                np.testing.assert_array_equal(keys[col].to_numpy(), f[col])
            np.testing.assert_array_equal(f["x"], x)
            np.testing.assert_array_equal(f["y"], y)
            output[LABELS[name]] = f["q"]
    return output


def summarize(keys, x, y, quantiles):
    forecasts = {"Last value": x[:, -1:], "Mean 10": x[:, -10:].mean(axis=1, keepdims=True)}
    forecasts.update({k: q[:, :, 1] for k, q in quantiles.items()})
    rows = []
    for model, point in forecasts.items():
        err = np.abs(y - point)
        table = keys.loc[keys.index.repeat(HORIZON)].reset_index(drop=True)
        table["model"] = model
        table["lead"] = np.tile(np.arange(1, HORIZON+1), len(keys))
        table["mae"] = err.ravel()
        table["scaled_mae"] = table.mae / table.scale
        if model in quantiles:
            lo, hi = quantiles[model][:,:,0], quantiles[model][:,:,2]
            table["coverage"] = ((lo <= y) & (y <= hi)).ravel().astype(float)
            table["width"] = (hi-lo).ravel() / table.scale
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def aggregate(rows, by):
    groups = ["model", *by]
    metrics = ["scaled_mae", "coverage", "width"]
    if "sensor" in by:
        metrics.append("mae")
    return rows.groupby(groups + ["engine"])[metrics].mean().groupby(groups).mean()


def plots(keys, x, y, quantiles, lead, sensor):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "axes.titleweight": "bold",
                         "axes.edgecolor": "#9fb4c2", "text.color": "#193550"})
    fig, (a,b) = plt.subplots(1, 2, figsize=(11,4.5), layout="constrained")
    for model, color in COLORS.items():
        if model in lead.index:
            a.plot(lead.loc[model].index, lead.loc[model].scaled_mae, "o-", ms=4,
                   color=color, label=model)
    a.set(xticks=range(1,11), xlabel="Cycles ahead", ylabel="MAE in training standard deviations")
    a.set_title("Forecast error by horizon")
    a.legend(frameon=False, fontsize=9)
    a.grid(axis="y", alpha=.2)
    s = sensor.scaled_mae.unstack(0)
    names = list(quantiles)
    gaps = (100*(1-s[names].div(s["Mean 10"], axis=0))).sort_values(names[0])
    gaps.index = gaps.index.str.replace("sensor_", "S")
    gaps.plot.barh(ax=b, color=[COLORS[m] for m in names], width=.78)
    b.set_title("Gain over the 10-cycle mean")
    b.set(xlabel="Error reduction (%)   /   positive is better", ylabel="")
    b.axvline(0, color="#193550", lw=.7)
    b.legend(frameon=False, fontsize=8)
    fig.savefig(ROOT / "performance.png", dpi=150, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)

    # Fixed illustration: last complete S11 forecast for the first engine.
    i = keys[(keys.sensor == "sensor_11") & (keys.engine == keys.engine.min())].index[-1]
    t = keys.loc[i, "origin"]
    future = t + np.arange(1,HORIZON+1)
    fig, axes = plt.subplots(1,len(names),figsize=(5.4*len(names),3.7),squeeze=False,sharey=True,layout="constrained")
    for ax, model in zip(axes[0], names):
        low, mid, high = quantiles[model][i].T
        ax.plot(np.arange(t-19,t+1), x[i,-20:], color="#8092a2", label="Observed")
        ax.axvline(t+.5, ls=":", color="grey")
        ax.fill_between(future,low,high,color=COLORS[model],alpha=.18,label="10th–90th percentile")
        ax.plot(future,mid,color=COLORS[model],label="Median")
        ax.plot(future,y[i],"o-",ms=3,color="#193550",label="Actual")
        ax.set_title(f"{model}   /   Engine {keys.engine[i]}, S11")
        ax.set(xlabel="Operating cycle", ylabel="Sensor reading")
        ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
        ax.margins(y=.23)
    fig.savefig(ROOT / "example.png",dpi=150,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=MODELS)
    args = parser.parse_args()
    keys, x, y = dataset()
    q = predictions(keys, x, y, args.models)
    rows = summarize(keys, x, y, q)
    summary = aggregate(rows, [])
    lead = aggregate(rows, ["lead"])
    sensor = aggregate(rows, ["sensor"])
    for name, table in [("summary", summary), ("lead", lead), ("sensor", sensor)]:
        table.to_csv(ROOT / f"{name}.csv",float_format="%.7f")
    engines = rows.groupby(["engine","model"]).scaled_mae.mean().unstack()
    engines.to_csv(ROOT/"engines.csv")
    paired = []
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(engines), (10000, len(engines)))
    for model in q:
        for base in ("Last value", "Mean 10"):
            diff = (engines[model] - engines[base]).to_numpy()
            low, high = np.quantile(diff[indices].mean(axis=1), [.025, .975])
            paired.append(dict(model=model, baseline=base, delta=diff.mean(),
                               wins=int((diff < 0).sum()), lower=low, upper=high))
    pd.DataFrame(paired).to_csv(ROOT/"paired.csv", index=False)
    plots(keys, x, y, q, lead, sensor)
    print(summary)


if __name__ == "__main__":
    main()
