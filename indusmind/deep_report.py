"""Render FD001 deep learning results from locally generated scores."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from .features import OUT

ROOT = OUT / "deep"
INK = "#193550"
COLORS = {"LSTM": "#007c71", "GRU": "#bd4c24", "TCN": "#6250ab"}


def main():
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#b8c8d2", "xtick.color": INK, "ytick.color": INK,
                         "axes.titleweight": "bold", "axes.titlelocation": "left"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    for name, color in COLORS.items():
        history = pd.read_csv(ROOT / f"{name}.csv")
        best = history.loc[history.stop_mae.idxmin()]
        for ax, col in zip(axes, ["train_loss", "stop_mae"]):
            ax.plot(history.epoch, history[col], label=name, color=color, lw=2)
            ax.grid(axis="y", alpha=.18)
            ax.set_xlabel("Epoch")
        axes[1].scatter(best.epoch, best.stop_mae, s=55, color=color, edgecolors="white", zorder=5)
    axes[0].set_title("Training loss   /   Smooth L1")
    axes[0].legend(frameon=False)
    axes[1].set_title("Stopping set MAE   /   cycles")
    fig.savefig(ROOT / "curves.png", dpi=145, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)
    scores = pd.read_csv(ROOT / "scores.csv", index_col=0)
    scores = scores.rename(index={"forest": "Random Forest", "xgboost": "XGBoost",
                           "tuned": "Tuned XGBoost", "capped": "Capped XGBoost",
                           "linear": "Linear", "ridge": "Ridge"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for ax, col, title in zip(axes, ["mae", "final30_mae"],
                               ["All matched cycles", "Final 30 cycles"]):
        s = scores[col].sort_values(ascending=False)
        bars = ax.barh(s.index, s, color=[COLORS.get(n, "#70859b") for n in s.index])
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_xlim(0, s.max()*1.22)
        ax.set_title(title)
        ax.set_xlabel("Mean absolute error in cycles   /   lower is better")
    fig.savefig(ROOT / "comparison.png", dpi=145, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)


if __name__ == "__main__":
    main()
