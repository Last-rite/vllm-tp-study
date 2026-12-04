"""Plot matched service effects and document-held-out verifier prediction errors."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path("results/kv/docqa_scale")
    service = json.loads((root / "results.json").read_text())["summary"]
    prediction = json.loads((root / "prediction.json").read_text())
    fig, (time, diag) = plt.subplots(
        1,
        2,
        figsize=(10.7, 4.1),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.5, 1]},
    )
    pairs = [
        ("C_vs_A_star", "Full policy vs Dynamo + fixed verifier"),
        ("B_vs_A_plus", "Joint vs worker-local choice"),
        ("C_vs_B", "Verifier history added"),
    ]
    colors = ["#3b6b96", "#b35623"]
    for k, (n, color) in enumerate(zip((2048, 512), colors)):
        rows = service[f"Doc2Dial/{n}"]["comparisons"]
        for j, (pair, _) in enumerate(pairs):
            point = rows[pair]["saved_ms"]
            lo, hi = rows[pair]["frame_sampling_ci_ms"]
            time.errorbar(
                point,
                j + (k - 0.5) * 0.22,
                xerr=[[max(0, point - lo)], [max(0, hi - point)]],
                fmt="o" if k == 0 else "s",
                capsize=3,
                color=color,
                label=f"{n:,}-token span" if j == 0 else None,
            )
    time.axvline(0, color="#777", lw=0.8)
    time.set_yticks(range(3), [p[1] for p in pairs])
    time.invert_yaxis()
    time.set_xlabel("Mean prefill time saved (ms per arrival)")
    time.set_title(
        "Routing on 4,219 support turns", loc="left", fontsize=12, fontweight="bold"
    )
    time.legend(frameon=False, fontsize=9)
    lab = ["Text", "Text + last failed fraction", "Last fraction alone"]
    for k, n in enumerate((2048, 512)):
        d = prediction[str(n)]["mae_fraction"]
        diag.bar(
            np.arange(3) + k * 0.37,
            [100 * d[a] for a in ("text", "feedback", "carry")],
            width=0.34,
            color=colors[k],
        )
    diag.set_xticks(np.arange(3) + 0.185, lab, rotation=18, ha="right", fontsize=9)
    diag.set_ylabel("Mean absolute error (percentage points)")
    diag.set_title(
        "Predicting verifier failures", loc="left", fontsize=12, fontweight="bold"
    )
    for ax in (time, diag):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("docs/figures/kv-docqa-scale.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
