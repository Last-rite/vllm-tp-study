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
            if task["group"] == "010-0to1":
                worker = str(int(joint) // 2)
                saving = mean(median(card["ordinary_ms"][worker]) - median(card["ms"][joint])
                              for card in (left, right))
            groups[task["group"]].append(saving)
    return list(groups.values())


def agent_pairs(root):
    rows = read(root / "openhands_final" / "timing.json")["rows"]
    return [[r["comparisons"][baseline]["saving"] for r in rows if r["stratum"] == category]
            for category, baseline in (("stay", "fallback"), ("other_donor", "fallback"),
                                       ("shared_move", "A_plus"))]


def transitions(root, output):
    contracts = contract_pairs(root)
    agents = agent_pairs(root)
    groups = contracts + agents
    assert [len(v) for v in groups] == [53, 181, 23, 6, 24]
    wins = [sum(t > 0 for t in values) for values in groups]
    assert wins == [51, 119, 22, 2, 23]
    fig = plt.figure(figsize=(7, 2.38))
    ax = fig.add_axes([.47, .22, .22, .64])
    labels = ["Unlock sole donor", "Switch donors", "Keep native prefix",
              "Switch donors", "Unlock sole donor"]
    baselines = ["Donor ordinary", "Local", "Fallback", "Fallback", "Local"]
    ys = [4.6, 3.6, 2.15, 1.15, .15]
    ax.set(ylim=(-.44, 5.2), xlim=(-18, 124), yticks=[], xticks=[0, 50, 100])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#798489")
    ax.axvline(0, color="#626d72", linewidth=.85)
    for x in [50, 100]:
        ax.axvline(x, color="#dbe0e1", lw=.6, zorder=0)
    ax.set_xlabel("Mean saving (ms)", fontsize=9, labelpad=1)
    for title, x in [("Decision by Joint", .01), ("Against", .338),
                     ("Saving", .805), ("Faster / timed", .98)]:
        fig.text(x, .91, title, ha="right" if x > .8 else "left", weight="bold")
    for i, (values, y) in enumerate(zip(groups, ys, strict=True)):
        frac = fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1]
        delta = mean(values)
        color = "#176b68" if delta > 0 else "#a74723"
        prefix = "ContractNLI" if i == 0 else "OpenHands" if i == 2 else ""
        if prefix:
            fig.text(.01, frac, prefix, color="#35464d", weight="bold", va="center")
        fig.text(.145, frac, labels[i], fontsize=8.7, va="center")
        fig.text(.338, frac, baselines[i], va="center")
        ax.hlines(y, min(0, delta), max(0, delta), color=color, lw=2)
        ax.plot(delta, y, marker="o" if delta > 0 else "D", color=color, ms=5)
        fig.text(.805, frac, f"{delta:+.2f}", ha="right", va="center", weight="bold")
        fig.text(.97, frac, f"{wins[i]} / {len(values)}", ha="right", va="center")
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, default=Path("paper/figures/scheduler_transitions.pdf"))
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    transitions(args.results, args.output)


if __name__ == "__main__":
    main()
