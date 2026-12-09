"""Draw the two attempt-stratified endpoints using the archived cohort."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["pdf.fonttype"] = 42

root = Path(__file__).resolve().parent
data = json.loads((root / "paired_evidence.json").read_text())["recorded_attempts"]
groups = ["1", "2", "8-10"]
ys = [2, 1, 0]
color = "#16576d"
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.85), sharey=True)
for ax in axes:
    ax.set_yticks(ys, ["1", "2", "8–10"])
    ax.set_ylim(-0.6, 2.6)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e4e7e9", linewidth=0.7)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Recorded attempts per issue")
rates = [1000 * data[g]["moves"] / data[g]["admitted"] for g in groups]
axes[0].barh(ys, rates, color=color, height=0.34)
for y, r in zip(ys, rates):
    axes[0].text(r + 0.13, y, f"{r:.2f}", va="center", fontsize=9)
axes[0].set_xlim(0, 8.7)
axes[0].set_xlabel("Replica changes per 1,000 turns")
for y, g in zip(ys, groups):
    row = data[g]
    v = row["saved_ms_per_admitted"]
    lo, hi = row["conditional_sampling95_ms"]
    axes[1].errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="o", color=color, capsize=3)
    axes[1].text(v, y + 0.18, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
axes[1].set_xlim(-0.04, 0.67)
axes[1].set_xlabel("GPU prefill saved per admitted turn (ms)")
axes[0].set_title("Placement changes", loc="left", fontsize=12, fontweight="bold")
axes[1].set_title("Saving over Local", loc="left", fontsize=12, fontweight="bold")
fig.subplots_adjust(left=0.13, right=0.98, bottom=0.24, top=0.86, wspace=0.20)
fig.savefig(root / "attempts_and_savings.pdf")
