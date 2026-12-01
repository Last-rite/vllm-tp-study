"""Plot the measured regret of both placements for each independent article family."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def draw(report, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharex=True, layout="constrained")
    for ax, split in zip(axes, ("validation", "test"), strict=True):
        records = sorted(report[split]["paired"], key=lambda r: r["family"])
        for i,r in enumerate(records):
            actual = r["active_A_B"]
            regret = [actual["AB".index(r["choice"][k])] - min(actual) for k in ("metadata", "margin_mse")]
            ax.plot(regret, [i,i], color="#8f979e", linewidth=1.5)
            ax.scatter(regret[0], i, s=70, facecolors="white", edgecolors="#305477", zorder=2)
            ax.scatter(regret[1], i, s=18, color="#b33c21", marker="D", zorder=3)
        ax.set_yticks(range(len(records)), [r["family"].replace("_"," ") for r in records], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(split.capitalize())
        ax.grid(axis="x", color="#dddddd", linewidth=.65)
        ax.set_axisbelow(True)
        ax.spines[["right","top"]].set_visible(False)
    fig.supxlabel("Extra active rows compared with the better donor")
    fig.legend(handles=[
        Line2D([],[],marker="o",linestyle="none",markerfacecolor="white",markeredgecolor="#305477",label="Metadata"),
        Line2D([],[],marker="D",linestyle="none",color="#b33c21",label="Margin + MSE"),
    ],loc="outside upper center", ncol=2, frameon=False)
    fig.savefig(output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    draw(json.loads(args.report.read_text()), args.output)
