"""Plot measured routing savings and the stability of the earlier L1 observation."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(directory):
    report = json.loads((directory/"report.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), layout="constrained")
    for ax, field, label in zip(axes, ("gain", "prior_l1_mae"),
                                ("Active rows saved per request", "Mean absolute error in prior L1")):
        for side, color, marker in (("far", "#a8500f", "s"), ("near", "#195c8a", "o")):
            rows = sorted((r for r in report["conditions"] if r["side"] == side), key=lambda r: r["k"])
            x = [r["k"] for r in rows]
            y = [r[field]["mean"] for r in rows]
            lo, hi = zip(*(r[field]["family_bootstrap_95"] for r in rows))
            ax.fill_between(x, lo, hi, color=color, alpha=0.13, linewidth=0)
            ax.plot(x, y, marker=marker, color=color, label="Nearest passage" if side=="near" else "Start of context")
        ax.set(xlabel="Copied context tokens (out of 40)", ylabel=label, xticks=x)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].axhline(0, color="black", lw=.7)
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(directory/"overlap.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path("results/kv/context_overlap"))
