"""Apply prespecified visibility masks to frozen donor predictions for the equal-hit sensitivity check."""
import argparse
import json
from pathlib import Path

import numpy as np

from analysis.kv_e1_oracle import digest


def select(row, visible):
    estimates = []
    for i, worker in enumerate("AB"):
        arm = "margin_mse" if worker in visible else "metadata"
        estimates.append(row["arms"][arm]["expected_rows"][i])
    return int(estimates[1] < estimates[0])


def summarize(directory):
    pred = directory / "predictions.jsonl"
    if digest(pred) != json.loads((directory / "freeze.json").read_text())["predictions"]:
        raise ValueError("predictions changed")
    rows = [json.loads(line) for line in pred.read_text().splitlines()]
    # Compute all choices before reading target labels.
    choices = {r["request"]: [select(r, v) for v in ("", "A", "B", "AB")] for r in rows}
    result = json.loads((directory / "report.json").read_text())
    output = {}
    for split, data in result.items():
        paired = data["paired"]
        chosen = np.array([choices[r["request"]] for r in paired])
        actual = np.array([r["active_A_B"] for r in paired])
        excess = np.take_along_axis(actual, chosen, axis=1) - actual.min(1)[:,None]
        gains = excess[:,0,None] - excess
        one_sided = gains[:,1:3].mean(1)
        draws = np.random.default_rng(20261201).choice(one_sided, (10000,len(paired))).mean(1)
        output[split] = {"families": len(paired), "mean_excess_rows_by_visible_worker":
                         dict(zip(("neither","A","B","both"), excess.mean(0), strict=True)),
                         "one_sided_balanced_mean_savings_vs_metadata": one_sided.mean(),
                         "paired_family_bootstrap_95": np.percentile(draws,[2.5,97.5]).tolist()}
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    print(json.dumps(summarize(p.parse_args().directory), indent=2))
