"""Summarize two complete, qualified E1 card files. Compare bridge timings before interpreting the ratio."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median, stdev, variance

from scipy.stats import t

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "results/kv/openhands_final"


def read(p):
    return json.loads(p.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cards", type=Path, nargs=2)
    args = parser.parse_args()
    cards = [read(p) for p in args.cards]
    panel_file = HERE / "baseline_timing_panel.json"
    design = hashlib.sha256(panel_file.read_bytes()).hexdigest()
    panel = read(panel_file)
    states = read(HERE / "inputs/baseline_states.json")
    if (
        len({c["uuid"] for c in cards}) != 2
        or len({c["job"] for c in cards}) != 1
        or any(c["design"] != design or "H100" not in c["device"] for c in cards)
    ):
        raise ValueError(
            "Expected two different H100s from the same allocation and frozen design"
        )
    measured = []
    accepted = []
    for card in cards:
        rows, counts = {}, {}
        for r in card["rows"]:
            rid = r["id"]
            s = states[rid]
            verify = s["donor"] is not None
            a = str(2 * s["native"] + int(verify))
            if rid in rows or set(r["ms"]) != {a}:
                raise ValueError(f"Unexpected ID or action: {rid}")
            if verify:
                if r["controls"][str(s["native"])]["passed"] is not True:
                    raise ValueError(f"Failed forced-fresh control: {rid}")
                counts[rid] = r["accepted"][a]
                if not 0 <= counts[rid] <= 2048:
                    raise ValueError(f"Invalid accepted rows: {rid}")
            ms = r["ms"][a]
            if len(ms) != 4 or any(v <= 0 or not math.isfinite(v) for v in ms):
                raise ValueError(f"Invalid timing: {rid}")
            rows[rid] = median(ms)
        if rows.keys() != states.keys():
            raise ValueError("Incomplete card results")
        measured.append(rows)
        accepted.append(counts)
    if accepted[0] != accepted[1]:
        raise ValueError("Accepted rows differ between physical cards")
    population = sum(s["population"] for s in panel)
    total, terms = 0.0, []
    for s in panel:
        N = s["population"]
        values = [mean(c[r["id"]] for c in measured) for r in s["sample"]]
        n = len(values)
        w = N / population
        total += w * mean(values)
        if N > n:
            terms.append((w * w * (1 - n / N) * variance(values) / n, n - 1))
    se2 = sum(v for v, _ in terms)
    df = se2**2 / sum(v**2 / d for v, d in terms) if se2 else math.inf
    half = t.ppf(0.9875, df) * math.sqrt(se2)
    base_interval = [total - half, total + half]
    archived = read(ARCHIVE / "timing.json")
    gain = archived["all_arrival_saved_ms"]["A_plus"]
    shared = [
        r["comparisons"]["A_plus"]["saving"]
        for r in archived["rows"]
        if r["stratum"] == "shared_move"
    ]
    h = (
        t.ppf(0.9875, 23)
        * 141
        / population
        * stdev(shared)
        * math.sqrt((1 - 24 / 141) / 24)
    )
    ratio_bounds = (
        [
            100 * min((gain + dg) / b for dg in (-h, h) for b in base_interval),
            100 * max((gain + dg) / b for dg in (-h, h) for b in base_interval),
        ]
        if base_interval[0] > 0
        else None
    )
    old_cards = [
        {r["id"]: r for r in read(ARCHIVE / f"service-{i}.json")["rows"]}
        for i in range(2)
    ]
    bridge = {}
    for rid in sorted(states.keys() & old_cards[0].keys()):
        a = str(2 * states[rid]["native"] + int(states[rid]["donor"] is not None))
        bridge[rid] = dict(
            archived_ms=mean(median(c[rid]["ms"][a]) for c in old_cards),
            new_ms=mean(c[rid] for c in measured),
        )
    print(
        json.dumps(
            dict(
                admissions=population,
                baseline_ms=total,
                baseline_sampling97_5_ms=base_interval,
                saved_ms=gain,
                percent=100 * gain / total,
                approx_joint_sampling95_percent=ratio_bounds,
                bridge=bridge,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
