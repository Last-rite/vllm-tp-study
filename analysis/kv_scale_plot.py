"""Plot the paired per-issue contribution to the four-arm service comparison."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


def main():
    src = Path("results/kv/four_arm_scale/service-results.json")
    result = json.loads(src.read_text())
    stats = result["comparisons"]["B_vs_A_plus"]
    assert not stats["unresolved"]

    def saving(row):
        return row["ms"]["A_plus"] - row["ms"]["B"]

    switches = sorted(
        (r for r in result["rows"] if r["acts"]["B"] != r["acts"]["A_plus"]),
        key=saving,
        reverse=True,
    )
    fig, ax = plt.subplots(figsize=(8, 4.1), layout="constrained")
    labels = []
    for i, row in enumerate(switches):
        value = saving(row)
        label = row["id"].split("__", 1)[1].replace("-", " #")
        labels.append(label)
        ax.barh(i, value, height=0.52, color="#226658" if value >= 0 else "#ab4833")
        ax.annotate(
            f"{value:+.1f}", (value, i), xytext=(5 if value >= 0 else -5, 0),
            textcoords="offset points", ha="left" if value >= 0 else "right", va="center",
        )
    identical = stats["issues"] - len(switches)
    labels.append(f"Same route ({identical} issues)")
    ax.scatter(0, len(switches), color="#364754", s=24, zorder=3)
    ax.axvline(0, color="#364754", linewidth=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    ax.margins(x=0.18, y=0.10)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Where did joint placement save time?", loc="left", fontweight="bold")
    ax.set_xlabel("Prefill time saved per issue (ms, positive favors joint placement)")
    fig.savefig("docs/figures/kv-four-arm-scale.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
