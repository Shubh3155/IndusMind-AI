"""FD001 training analysis. Run from the repository root."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .cmapss import load

OUT = Path("artifacts/fd001")
INK, BLUE, RED = "#132f48", "#00796f", "#c34b24"


def correlations(frame):
    x = frame.filter(like="sensor_")
    return x.loc[:, x.nunique() > 1].corrwith(frame.rul).reindex(x.columns)


def summarize(frame):
    x = frame.filter(like="sensor_")
    by_engine = frame.groupby("engine").apply(correlations)
    summary = x.agg(["nunique", "min", "max", "mean", "std"]).T
    summary["pooled_r"] = correlations(frame)
    summary["median_engine_r"] = by_engine.median()
    summary["negative_r"] = (by_engine < 0).sum()
    summary["positive_r"] = (by_engine > 0).sum()
    summary["undefined_r"] = by_engine.isna().sum()
    return summary, by_engine


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=145, bbox_inches="tight", pad_inches=.25)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load(Path("data/raw/train_FD001.txt"))
    summary, engines = summarize(d)
    summary.to_csv(OUT / "sensors.csv", float_format="%.6f", na_rep="NA")
    engines.to_csv(OUT / "engine_correlations.csv", float_format="%.6f", na_rep="NA")
    active = summary.index[summary["nunique"] > 1]
    pairs = d[active].corr()
    pairs.to_csv(OUT / "pairs.csv", float_format="%.6f")
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#b8c8d2", "xtick.color": INK, "ytick.color": INK,
                         "axes.titleweight": "bold", "axes.titlelocation": "left"})
    life = d.groupby("engine").size()
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.hist(life, bins=np.arange(120, 381, 20), color=BLUE, edgecolor="white")
    ax.axvline(life.median(), color=RED, ls="--", label=f"Median = {life.median():.0f} cycles")
    ax.set(xlabel="Cycles to failure", ylabel="Engines")
    ax.set_title(f"01   /   Engine life ranges from {life.min()} to {life.max()} cycles", pad=15)
    ax.legend(frameon=False)
    save(fig, "lifetimes")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    for ax, col, color in zip(axes, ["sensor_11", "sensor_12"], [RED, BLUE]):
        q = d[d.rul < 120].groupby(d.rul // 10)[col].quantile([.25, .5, .75]).unstack()
        t = q.index * 10 + 4.5
        ax.fill_between(t, q[.25], q[.75], color=color, alpha=.15)
        ax.plot(t, q[.5], "o-", color=color, lw=2, ms=4)
        ax.set(xlim=(120, 0), xlabel="Remaining cycles → failure")
        ax.set_title(col.replace("_", " ").title(), color=color)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("02   /   Final 120 cycles   •   Median and middle 50% of readings per 10 cycles",
                 x=.06, ha="left", weight="bold")
    fig.tight_layout(pad=1.5)
    save(fig, "approach")

    fig, ax = plt.subplots(figsize=(10, 6))
    rng = np.random.default_rng(31)
    for i, col in enumerate(active):
        v = engines[col].dropna()
        ax.scatter(v, i + rng.uniform(-.19, .19, len(v)), s=10, alpha=.38,
                   c=np.where(v < 0, RED, BLUE), edgecolors="none")
        ax.scatter(summary.loc[col, "pooled_r"], i, marker="D", s=36,
                   color=INK, edgecolors="white", linewidths=.6, zorder=4)
    ax.axvline(0, color="#a3b7c5", lw=1)
    ax.set_yticks(range(len(active)), [c.replace("sensor_", "S") for c in active])
    ax.invert_yaxis()
    ax.set(xlim=(-1, 1), xlabel="Rises toward failure     ←     Pearson r with remaining life     →     Falls toward failure")
    ax.set_title("03   /   One dot per engine   •   Diamonds show the pooled correlation", pad=15)
    ax.grid(axis="y", alpha=.14)
    fig.text(.12, -.04, "Constant channels omitted (S1, S5, S10, S16, S18, S19). S6 varies on 62 engines only.")
    save(fig, "directions")

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(pairs, cmap="RdBu", vmin=-1, vmax=1)
    labels = [s.replace("sensor_", "S") for s in active]
    ax.set_xticks(range(len(labels)), labels, rotation=45)
    ax.set_yticks(range(len(labels)), labels)
    for i, j in zip(*np.where(np.tril(abs(pairs.values), -1) >= .8)):
        ax.text(j, i, f"{pairs.iloc[i,j]:.2f}", color="white", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=.8, label="Pearson r")
    ax.set_title("04   /   Sensor pairs   •   Labels mark |r| ≥ 0.80", pad=16)
    save(fig, "pairs")


if __name__ == "__main__":
    main()
