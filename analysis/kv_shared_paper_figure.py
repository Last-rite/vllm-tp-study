"""Render the structural repeat-dose and physically timed policy comparisons."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def main():
    data = Path("results/kv/shared_papers")
    conditions = json.loads((data / "workload-conditions.json").read_text())[
        "followup_dose"
    ]
    results = json.loads((data / "confirmation-results.json").read_text())["summary"]
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.3), layout="constrained")
    for field, label, col in [
        ("eligible", "At least one usable donor", "#14598d"),
        ("dual", "Two distinct donors", "#b44f2b"),
    ]:
        doses = sorted({r["dose"] for r in conditions})
        ys = [
            [100 * r[field] / r["arrivals"] for r in conditions if r["dose"] == v]
            for v in doses
        ]
        ax[0].fill_between(
            doses, np.min(ys, axis=1), np.max(ys, axis=1), color=col, alpha=0.16
        )
        ax[0].plot(doses, np.mean(ys, axis=1), "-o", color=col, label=label)
    ax[0].set(
        title="When do usable histories exist?",
        xlabel="Real follow-ups retained at fixed load (%)",
        ylabel="Eligible share of 1,629 arrivals (%)",
        xticks=doses,
    )
    ax[0].legend(frameon=False, loc="upper left")
    for i, (key, label, col) in enumerate(
        [
            ("carry", "Always carry the count", "#b44f2b"),
            ("context_only", "Context only", "#387045"),
            ("selective_history", "Selective history", "#14598d"),
        ]
    ):
        vals = [
            results[reg]["0"][key]["metadata"]
            for reg in ("stable", "switched", "paired")
        ]
        m = np.array([v["mean"] for v in vals])
        ci = np.array([v["paper_bootstrap_95"] for v in vals])
        ax[1].errorbar(
            np.arange(3) + (i - 1) * 0.125,
            m,
            yerr=np.abs(ci.T - m),
            fmt="o",
            color=col,
            capsize=3,
            label=label,
        )
    ax[1].axhline(0, color="#555", linewidth=1)
    ax[1].set(
        title="Which donor should serve the question?",
        xticks=[0, 1, 2],
        xticklabels=["Note retained", "Note switched", "Balanced pair"],
        ylabel="ms saved per target vs original metadata",
    )
    ax[1].legend(frameon=False, fontsize=8)
    for a in ax:
        a.spines[["right", "top"]].set_visible(False)
        a.grid(axis="y", alpha=0.17)
    fig.savefig("docs/figures/kv-shared-papers.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
