"""Plot the per-switch row counts and paired H100 prefill savings."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.kv_cache_residency import read


def main():
    d = read(Path("results/kv/ide_gpu_pilot/analysis.json"))
    fig, axes = plt.subplots(
        1, 2, figsize=(9.4, 3.9), layout="constrained", sharey=True
    )
    styles = [
        (
            "ordinary_to_verify",
            "Ordinary prefill to verification",
            "Rows accepted out of 512",
            "#167066",
        ),
        (
            "verify_to_verify",
            "Verification on a different worker",
            "Additional accepted rows versus baseline",
            "#8b4d91",
        ),
    ]
    for ax, (group, title, xlabel, color) in zip(axes, styles):
        rows = [r for r in d["rows"] if r["group"] == group]
        gain = [r["saved_ms"] for r in rows]
        x = [r["joint_rows"] - (r["local_rows"] or 0) for r in rows]
        ax.axhline(0, color="#242424", linewidth=0.9)
        ax.scatter(
            x, gain, s=25, alpha=0.7, color=color, edgecolors="white", linewidths=0.4
        )
        ax.set_title(f"{title} ({len(rows)} requests)", fontsize=11)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", alpha=0.15)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Prefill time saved by joint placement (ms)")
    fig.savefig("docs/figures/kv-ide-pilot.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
