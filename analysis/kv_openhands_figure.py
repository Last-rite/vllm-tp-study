"""Render the full-corpus opportunity funnel and the recorded per-donor H100 timings."""

from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def main():
    p = Path("results/kv/openhands_loops")
    table = json.loads((p / "audit.json").read_text())["workload"]
    real = json.loads((p / "natural-measured.json").read_text())["rows"]
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(11.2, 4.8),
        gridspec_kw={"width_ratios": [1, 1.15]},
        layout="constrained",
    )
    for lay, label, color, offset in [
        ("append", "Cumulative transcript", "#23628a", -0.08),
        ("tail4k", "Last 4K tokens", "#ad4d2f", 0.08),
    ]:
        counts = table[lay]["stage_counts"]
        a.plot(
            np.arange(4) + offset,
            [
                counts[k]
                for k in ("candidate", "prior_distinct_context", "ready", "dual")
            ],
            marker="o",
            color=color,
            label=label,
        )
    a.set(
        yscale="log",
        xticks=np.arange(4),
        xticklabels=[
            "Long tool\nresult",
            "Text seen in\nother context",
            "One or more\nready donors",
            "Two distinct\nready donors",
        ],
        ylabel="Arrivals among 114,461 calls (log scale)",
        title="Which requests reach a routing choice?",
    )
    a.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    a.legend(frameon=False, fontsize=9)
    for i, r in enumerate(real):
        x = r["gains"]
        b.plot(x, [i, i], color="#aeb8bd", zorder=1)
        for w, c in ((0, "#23628a"), (1, "#ad4d2f")):
            b.scatter(
                x[w],
                i,
                color=c,
                marker=("o", "s")[w],
                label=("Worker 0", "Worker 1")[w] if not i else None,
                zorder=2,
            )
    b.axvline(0, color="black", linewidth=1)
    b.set(
        yticks=range(len(real)),
        yticklabels=[r["issue"].split("__")[1] for r in real],
        xlabel="Service ms saved vs fresh on the same input",
        title="Do the recorded donor routes beat fresh?",
    )
    b.invert_yaxis()
    b.legend(frameon=False, fontsize=9)
    for ax in (a, b):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=0.18)
    fig.savefig("docs/figures/kv-openhands-loops.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
