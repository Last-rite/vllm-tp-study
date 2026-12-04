"""Plot paired service changes from the public artifacts at research commit 844c5ae.

Usage: python analysis/kv_scheduler_paper_figure.py /path/to/research/results/kv
"""
import argparse
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def contract_pairs(root):
    groups = {"010-0to1": [], "010-1to1": []}
    seen = set()
    for release in ("contract_validation", "contract_census"):
        folder = root / release
        tasks = read(folder / "service-panel.json")["tasks"]
        cards = read(folder / "service-raw.json")["cards"]
        assert len(cards) == 2
        for task, left, right in zip(tasks, cards[0]["rows"], cards[1]["rows"], strict=True):
            key = (task["i"], task["n"])
            assert all((row["i"], row["n"]) == key for row in (left, right))
            if task["n"] != 2048 or task["group"] not in groups:
                continue
            assert key not in seen
            seen.add(key)
            local, joint = (str(task["choices"][arm]) for arm in ("A_plus", "B"))
            saving = mean(median(card["ms"][local]) - median(card["ms"][joint])
                          for card in (left, right))
            groups[task["group"]].append(saving)
    return list(groups.values())


def agent_pairs(root):
    rows = read(root / "openhands_final" / "timing.json")["rows"]
    return [[r["comparisons"][baseline]["saving"] for r in rows if r["stratum"] == category]
            for category, baseline in (("stay", "fallback"), ("other_donor", "fallback"),
                                       ("shared_move", "A_plus"))]


def panel(axis, groups, labels, title, expected_wins):
    rng = np.random.default_rng(42)
    axis.axvline(0, color="#555555", linewidth=0.8, linestyle="--", zorder=1)
    for pos, (values, wins) in enumerate(zip(groups, expected_wins, strict=True)):
        assert sum(v > 0 for v in values) == wins
        axis.scatter(values, pos + rng.uniform(-0.16, 0.16, len(values)), s=8,
                     color="#2c6e93", alpha=0.55, linewidths=0, zorder=2)
        axis.scatter(mean(values), pos, s=29, marker="D", facecolor="#a4430c",
                     edgecolor="white", linewidth=0.6, zorder=3)
    axis.set(yticks=range(len(labels)), yticklabels=labels, xlabel="GPU prefill saved (ms)")
    axis.set_ylim(len(labels) - 0.55, -0.5)
    axis.set_title(title, loc="left", fontweight="bold")
    axis.grid(axis="x", color="0.90", linewidth=0.5)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, default=Path("paper/figures/scheduler_transitions.pdf"))
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.74), layout="constrained")
    contracts, agents = contract_pairs(args.results), agent_pairs(args.results)
    assert [len(g) for g in contracts + agents] == [53, 181, 23, 6, 24]
    panel(axes[0], contracts, ["Unlock (53)", "Rank (181)"], "(a) ContractNLI", [53, 119])
    panel(axes[1], agents, ["Stay (23)", "Rank (6)", "Unlock (24)"], "(b) OpenHands", [22, 2, 23])
    fig.savefig(args.output, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
