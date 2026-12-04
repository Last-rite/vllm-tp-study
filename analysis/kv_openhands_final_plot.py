"""Plot each measured request in the OpenHands paired decision experiment."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot():
    root = Path("results/kv/openhands_final")
    data = json.loads((root / "timing.json").read_text())
    fig, ax = plt.subplots(figsize=(8.4, 3.9), layout="constrained")
    colors = ["#306981", "#306981", "#a25c2b"]
    labels = [
        "Keep ordinary prefill\nB vs fallback · all 23",
        "Choose another donor\nB vs fallback · all 6",
        "Move to the sole donor\nB vs A+ · 24 of 141",
    ]
    for j, (st, a) in enumerate(
        [("stay", "fallback"), ("other_donor", "fallback"), ("shared_move", "A_plus")]
    ):
        v = sorted(
            r["comparisons"][a]["saving"] for r in data["rows"] if r["stratum"] == st
        )
        y = 2 - j
        shifts = (np.arange(len(v)) * 0.61803398875 % 1 - 0.5) * 0.29
        ax.scatter(v, y + shifts, s=22, color=colors[j], alpha=0.75, linewidth=0)
        ax.scatter(
            np.mean(v),
            y,
            marker="D",
            s=55,
            color="#202623",
            edgecolor="white",
            linewidth=0.8,
            zorder=4,
            label="Mean within group" if j == 0 else None,
        )
    ax.axvline(0, color="#595956", lw=1, ls="--")
    ax.set_yticks([2, 1, 0], labels)
    ax.set_ylim(-0.53, 2.58)
    ax.set_xlabel(
        "Paired prefill time saved by joint routing (ms per measured request)"
    )
    ax.set_title("OpenHands routing decisions on two H100s", loc="left", weight="bold")
    ax.grid(axis="x", color="#dfdfdf", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    fig.savefig("docs/figures/kv-openhands-final.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    plot()
