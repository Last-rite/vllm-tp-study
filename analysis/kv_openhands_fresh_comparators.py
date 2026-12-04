"""Compare sealed OpenHands choices against fresh using the actual replay waits."""

import json
from collections import defaultdict
from statistics import median

from analysis.kv_cache_residency import read
from analysis.kv_joint_finish_breakpoints import cost_difference
from analysis.kv_openhands_hardware import gain
from analysis.kv_openhands_history_ablation import (
    CHOICES,
    ORIGINAL,
    archived_bank,
    interval,
)
from analysis.kv_openhands_missing_routes import SEAL, STAGE
from analysis.kv_openhands_replication import checked_packet


def compare():
    raw = archived_bank()
    raw.update(checked_packet(STAGE, SEAL, with_timings=True))
    cells = defaultdict(list)
    verified = defaultdict(int)
    longer = defaultdict(int)
    for r, original in zip(read(CHOICES)["rows"], read(ORIGINAL)["rows"], strict=True):
        assert r["issue"] == original["tag"]
        choices = {**original["choices"]["replay"], **r["choices"]["replay"]}
        fresh = choices["fresh"]
        selective = choices["selective_history"]
        blind = original["choices"]["equal"]["selective_history"]
        comparisons = {
            k + "_over_fresh": (fresh, choices[k])
            for k in ("origin", "full_context", "selective_history")
        }
        comparisons.update(
            queue_blind_selective_over_fresh=(fresh, blind),
            selective_over_queue_blind=(blind, selective),
            always_verify_shortest_over_fresh=(fresh, fresh + 1),
            selective_over_always_verify_same_worker=(
                2 * (selective // 2) + 1,
                selective,
            ),
        )
        gains = [gain(raw[k]) if k in raw else None for k in r["ids"]]
        waits = [max(0, -r["gap"]), max(0, r["gap"])]
        for name, (before, after) in comparisons.items():
            samples = cost_difference(before, after, r["gap"], gains)
            cells[name].append(None if samples is None else float(median(samples)))
            verified[name] += after % 2
            longer[name] += waits[after // 2] > 0
    return {
        name: dict(
            requests=len(v),
            missing=v.count(None),
            observed_sum_ms=sum(value for value in v if value is not None),
            verified=verified[name],
            picked_longer_wait=longer[name],
            savings_ms=interval(v) if None not in v else None,
        )
        for name, v in cells.items()
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
