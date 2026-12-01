"""Plot family-paired L1 gains on unseen articles before and after adding exact runs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


if __name__ == "__main__":
    out = Path("results/kv/exact_runs")
    results = json.loads((out/"report.json").read_text())
    fig, ax = plt.subplots(figsize=(7,4), layout="constrained")
    doses = [0,10,20,30,40]
    for name, label, offset, color in [
            ("l1_without_exact","Token-set metadata",-0.9,"#a74b16"),
            ("l1_after_exact","Token-set metadata + exact runs",0.9,"#165885")]:
        stats = [results["by_dose"][str(d)]["paired"][name] for d in doses]
        means = [s["mean"] for s in stats]
        lo, hi = zip(*(s["family_bootstrap_95"] for s in stats))
        ax.errorbar([d+offset for d in doses], means,
                    yerr=[[m-l for m,l in zip(means,lo)], [h-m for m,h in zip(means,hi)]],
                    fmt="o", capsize=4, color=color, label=label)
    ax.axhline(0, color="#333333", linewidth=.8)
    ax.set(xlabel="Copied context tokens (out of 40)", ylabel="Mean rows saved by adding prior L1",
           title="Incremental value of L1 on 16 unseen articles", xticks=doses)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.18)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"l1_gain.png", dpi=180)
    plt.close(fig)
