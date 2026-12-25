"""Plot held-out FD001 endpoints from the frozen evaluation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .features import OUT

ROOT = OUT / "final"
INK, BLUE, RED = "#15324a", "#00796d", "#bd4724"


def main():
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#b8c8d2", "xtick.color": INK, "ytick.color": INK,
                         "axes.titleweight": "bold", "axes.titlelocation": "left"})
    scores = pd.read_csv(ROOT / "scores.csv", index_col=0)
    scores.index = [
        {"capped":"Capped XGBoost", "forest":"Random Forest", "xgboost":"XGBoost",
         "tuned":"Tuned XGBoost", "linear":"Linear", "ridge":"Ridge"}.get(m,m)
        for m in scores.index]
    fig, axes = plt.subplots(1, 2, figsize=(10,4), layout="constrained")
    for a, col, title in zip(axes, ["mae","rmse"], ["Mean absolute error", "Root mean squared error"]):
        s = scores[col].sort_values(ascending=False)
        bars = a.barh(s.index, s, color=[BLUE if m == "Capped XGBoost" else "#647f98" for m in s.index])
        a.bar_label(bars, fmt="%.2f", padding=4)
        a.set_xlim(0, s.max()*1.23)
        a.set_xlabel("Cycles   /   lower is better")
        a.set_title(title)
    fig.savefig(ROOT/"models.png", dpi=155, bbox_inches="tight")
    plt.close(fig)
    d = pd.read_csv(ROOT/"predictions.csv")
    e = d.capped - d.rul
    fig, (a,b) = plt.subplots(1, 2, figsize=(10,4.3), layout="constrained")
    a.plot([0,150],[0,150],ls="--",color=INK, lw=1)
    a.axhline(125,color="#91a3b4",ls=":",lw=1.5)
    a.text(2,130,"Training cap = 125",fontsize=9)
    for ax, y in [(a,d.capped),(b,e)]:
        ax.scatter(d.rul, y, c=np.where(e>0,RED,BLUE),s=28,alpha=.82,edgecolors="white",linewidths=.45)
        ax.set_xlim(0,151)
        ax.set_xlabel("Actual remaining cycles")
    a.set(ylim=(0,151),ylabel="Predicted remaining cycles")
    a.set_title("Capped XGBoost   /   100 engines")
    b.axhline(0,color=INK,lw=1)
    b.set(ylim=(-51,51),ylabel="Prediction minus actual (cycles)")
    b.set_title("Orange overestimates, teal underestimates", fontsize=11)
    for i in [e.idxmax(),e.idxmin()]:
        b.annotate(f"Engine {d.engine[i]}", (d.rul[i],e[i]), xytext=(-18,8 if e[i]>0 else -14),
                   textcoords="offset points",fontsize=9)
    fig.savefig(ROOT/"errors.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
